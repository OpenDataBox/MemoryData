"""Bridge the official DB-Bench lifecycle to the shared AgentWrapper."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Sequence


PREVIOUS_SAMPLE_MARKER = "{previous_sample_utilization_target_position}"


def configure_upstream_import(root: Path) -> None:
    root = root.resolve()
    required = root / "src" / "tasks" / "instance" / "db_bench"
    if not required.is_dir():
        raise FileNotFoundError(f"Invalid LifelongAgentBench checkout: {root}")
    loaded_src = sys.modules.get("src")
    if loaded_src is not None:
        loaded_paths = [
            Path(path).resolve() for path in getattr(loaded_src, "__path__", [])
        ]
        if not any(root in path.parents or path == root for path in loaded_paths):
            raise RuntimeError(
                "A different top-level 'src' package is already loaded; run DB-Bench "
                "through its dedicated process entrypoint"
            )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def import_upstream_symbols() -> dict[str, Any]:
    from src.agents.agent import Agent
    from src.callbacks.callback import CallbackArguments
    from src.callbacks.instance.previous_sample_utilization_callback import (
        PreviousSampleUtilizationCallback,
    )
    from src.factories.chat_history_item import ChatHistoryItemFactory
    from src.factories.chat_history_item.offline.task_requirement import (
        TASK_REQUIREMENT_DICT,
    )
    from src.tasks.instance.db_bench.container import DBBenchContainer
    from src.tasks.instance.db_bench.task import DBBench
    import src.tasks.instance.db_bench.task as task_module
    from src.tasks.task import AgentAction
    from src.typings import (
        ChatHistoryItem,
        Role,
        SampleStatus,
        Session,
        SessionEvaluationOutcome,
        TaskName,
    )

    return locals()


def create_prompt_factory_file(
    destination: Path, symbols: dict[str, Any]
) -> tuple[Path, str]:
    import json

    suffix = f"""

{PREVIOUS_SAMPLE_MARKER}

Now, I will give you the question that you need to solve."""
    first_prompt = (
        symbols["TASK_REQUIREMENT_DICT"][symbols["TaskName"].DB_BENCH] + suffix
    )
    payload = {
        "value": {
            "0": {"role": "user", "content": first_prompt},
            "1": {"role": "agent", "content": "OK."},
        }
    }
    rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    destination.write_text(rendered, encoding="utf-8")
    return destination, first_prompt


class _ContainersProxy:
    def __init__(
        self,
        delegate: Any,
        *,
        bind_host: str,
        mem_limit: str | None,
        nano_cpus: int | None,
    ):
        self._delegate = delegate
        self._bind_host = bind_host
        self._mem_limit = mem_limit
        self._nano_cpus = nano_cpus

    def get(self, *args: Any, **kwargs: Any) -> Any:
        return self._delegate.get(*args, **kwargs)

    def run(self, *args: Any, **kwargs: Any) -> Any:
        ports = kwargs.get("ports") or {}
        if ports:
            host_port = next(iter(ports.values()))
            kwargs["ports"] = {"3306/tcp": (self._bind_host, host_port)}
        kwargs["privileged"] = False
        kwargs.setdefault("network_mode", "bridge")
        if self._mem_limit:
            kwargs["mem_limit"] = self._mem_limit
        if self._nano_cpus:
            kwargs["nano_cpus"] = self._nano_cpus
        return self._delegate.run(*args, **kwargs)


class _DockerClientProxy:
    def __init__(self, delegate: Any, **policy: Any):
        self._delegate = delegate
        self.containers = _ContainersProxy(delegate.containers, **policy)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


def build_task_and_callback(
    *,
    symbols: dict[str, Any],
    dataset_json_path: Path,
    prompt_factory_path: Path,
    original_first_user_prompt: str,
    max_round: int,
    mysql_image: str,
    previous_sample_utilized_count: int,
    bind_host: str = "127.0.0.1",
    mem_limit: str | None = "1g",
    nano_cpus: int | None = 2_000_000_000,
) -> tuple[Any, Any]:
    DBBenchContainer = symbols["DBBenchContainer"]
    task_module = symbols["task_module"]

    class ConfiguredContainer(DBBenchContainer):
        def __init__(self) -> None:
            container_module = sys.modules[DBBenchContainer.__module__]
            original_from_env = container_module.docker.from_env

            def isolated_from_env(*args: Any, **kwargs: Any) -> _DockerClientProxy:
                return _DockerClientProxy(
                    original_from_env(*args, **kwargs),
                    bind_host=bind_host,
                    mem_limit=mem_limit,
                    nano_cpus=nano_cpus,
                )

            container_module.docker.from_env = isolated_from_env
            try:
                super().__init__(image=mysql_image)
            finally:
                container_module.docker.from_env = original_from_env

    original_container = task_module.DBBenchContainer
    task_module.DBBenchContainer = ConfiguredContainer
    try:
        factory = symbols["ChatHistoryItemFactory"](str(prompt_factory_path))
        task = symbols["DBBench"](
            task_name=symbols["TaskName"].DB_BENCH,
            chat_history_item_factory=factory,
            data_file_path=str(dataset_json_path),
            max_round=max_round,
        )
    finally:
        task_module.DBBenchContainer = original_container
    try:
        callback = symbols["PreviousSampleUtilizationCallback"](
            original_first_user_prompt=original_first_user_prompt,
            utilized_sample_count=previous_sample_utilized_count,
        )
    except BaseException:
        # DBBench constructs its MySQL container eagerly. If callback setup
        # fails after task construction, release that container before the
        # partially initialized task can escape this factory.
        task.release()
        raise
    return task, callback


def split_official_history(
    finalized_first_prompt: str,
    original_first_prompt: str,
) -> tuple[str, str]:
    """Split callback-injected prior samples from the immutable task prompt."""
    if original_first_prompt.count(PREVIOUS_SAMPLE_MARKER) != 1:
        raise ValueError(
            "Original DB-Bench prompt must contain exactly one history marker"
        )
    prefix, suffix = original_first_prompt.split(PREVIOUS_SAMPLE_MARKER, 1)
    if not finalized_first_prompt.startswith(
        prefix
    ) or not finalized_first_prompt.endswith(suffix):
        raise RuntimeError(
            "Official DB-Bench callback changed text outside the previous-sample marker"
        )
    suffix_start = (
        len(finalized_first_prompt) - len(suffix)
        if suffix
        else len(finalized_first_prompt)
    )
    injected_history = finalized_first_prompt[len(prefix) : suffix_start]
    if injected_history == PREVIOUS_SAMPLE_MARKER:
        injected_history = ""
    if not injected_history.strip():
        # The official callback replaces an empty history with a newline. Keep
        # that whitespace in the live prompt while still exposing no memory to
        # the memory system.
        return "", prefix + injected_history + suffix
    return injected_history, prefix + suffix


def partition_chat_history(
    chat_history: Any,
    role_dict: dict[Any, str],
    original_first_prompt: str,
) -> tuple[str, str]:
    """Return ``(prior-memory, live-query)`` without losing visible history."""
    if chat_history.get_value_length() < 3:
        raise RuntimeError(
            "DB-Bench inference requires the task prompt and current question"
        )
    finalized_first_prompt = chat_history.get_item_deep_copy(0).content
    prior_memory, live_first_prompt = split_official_history(
        finalized_first_prompt,
        original_first_prompt,
    )
    serialized = chat_history.get_value_str(role_dict, start_index=0, end_index=None)
    if serialized.count(finalized_first_prompt) != 1:
        raise RuntimeError(
            "Unable to identify the official first prompt exactly once in chat history"
        )
    live_query = serialized.replace(finalized_first_prompt, live_first_prompt, 1)
    return prior_memory, live_query


def _normalize_wrapper_response(response: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(response, str):
        return response, {}
    if not isinstance(response, dict):
        raise TypeError(
            "AgentWrapper query response must be a string or mapping, got "
            f"{type(response).__name__}"
        )
    output = response.get("output")
    if not isinstance(output, str):
        raise TypeError("AgentWrapper query response has no string 'output' field")
    return output, {key: value for key, value in response.items() if key != "output"}


def build_agent(
    symbols: dict[str, Any],
    *,
    original_first_prompt: str,
    initialize_agent: Callable[[str, int], Any],
) -> Any:
    """Build one method-neutral official Agent backed by AgentWrapper."""
    Agent = symbols["Agent"]
    Role = symbols["Role"]
    ChatHistoryItem = symbols["ChatHistoryItem"]

    class AgentWrapperDBBenchAgent(Agent):
        def __init__(self) -> None:
            self.wrapper: Any | None = None
            self.sample_index: int | None = None
            self.prior_memory: str | None = None
            self.responses: list[dict[str, Any]] = []
            self.last_error: str | None = None

        def begin_sample(self, sample_index: int) -> None:
            self.wrapper = None
            self.sample_index = int(sample_index)
            self.prior_memory = None
            self.responses = []
            self.last_error = None

        def _inference(self, chat_history: Any) -> Any:
            if self.sample_index is None:
                raise RuntimeError(
                    "begin_sample(sample_index) must be called before inference"
                )
            prior_memory, live_query = partition_chat_history(
                chat_history,
                self.get_role_dict(),
                original_first_prompt,
            )
            if self.wrapper is None:
                self.prior_memory = prior_memory
                self.wrapper = initialize_agent(prior_memory, self.sample_index)
            elif prior_memory != self.prior_memory:
                raise RuntimeError(
                    "Official previous-sample history changed within one sample"
                )
            try:
                raw_response = self.wrapper.send_message(
                    live_query,
                    memorizing=False,
                    query_id=self.sample_index * 1000 + len(self.responses),
                    context_id=self.sample_index,
                )
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise
            output, metadata = _normalize_wrapper_response(raw_response)
            self.responses.append({"output": output, **metadata})
            return ChatHistoryItem(role=Role.AGENT, content=output)

        def get_role_dict(self) -> dict[Any, str]:
            return {Role.USER: "user", Role.AGENT: "assistant"}

        @property
        def api_call_count(self) -> int:
            return sum(int(item.get("api_call_count", 1)) for item in self.responses)

        @property
        def input_tokens(self) -> int:
            return sum(int(item.get("input_len") or 0) for item in self.responses)

        @property
        def output_tokens(self) -> int:
            return sum(int(item.get("output_len") or 0) for item in self.responses)

        @property
        def latency_seconds(self) -> float:
            return sum(
                float(item.get("query_time_len") or 0.0) for item in self.responses
            )

        def model_outputs(self) -> list[str]:
            return [str(item["output"]) for item in self.responses]

        def trace_dicts(self) -> list[dict[str, Any]]:
            return [
                {key: value for key, value in item.items() if key != "output"}
                for item in self.responses
            ]

    return AgentWrapperDBBenchAgent()


def replay_previous_sessions(
    *,
    symbols: dict[str, Any],
    callback: Any,
    task: Any,
    agent: Any,
    sessions: Sequence[Any],
) -> None:
    callback.utilized_session_list = []
    replayed: list[Any] = []
    for session in sessions:
        args = symbols["CallbackArguments"](
            current_session=session, task=task, agent=agent, session_list=replayed
        )
        callback.on_task_complete(args)
        replayed.append(session)


def run_original_session(
    *,
    symbols: dict[str, Any],
    task: Any,
    callback: Any,
    agent: Any,
    sample_index: int,
    prior_sessions: Sequence[Any],
) -> Any:
    session = symbols["Session"](
        task_name=task.task_name, sample_index=str(sample_index)
    )
    args = symbols["CallbackArguments"](
        current_session=session, task=task, agent=agent, session_list=prior_sessions
    )
    callback.on_session_create(args)
    task.reset(session)
    while session.sample_status == symbols["SampleStatus"].RUNNING:
        agent.inference(session)
        callback.on_agent_inference(args)
        task.interact(session)
    task.complete(session)
    callback.on_task_complete(args)
    return session


def parse_model_actions(
    symbols: dict[str, Any], outputs: Iterable[str]
) -> tuple[list[str], str | None, bool, list[dict[str, Any]]]:
    predicted_sql: list[str] = []
    final_answer: str | None = None
    valid = True
    parsed_rows: list[dict[str, Any]] = []
    output_list = list(outputs)
    if not output_list:
        valid = False
    for output in output_list:
        parsed = symbols["DBBench"]._parse_agent_response(output)
        parsed_rows.append(
            {
                "action": str(parsed.action),
                "content": parsed.content,
                "finish_reason": parsed.finish_reason,
            }
        )
        if (
            parsed.action == symbols["AgentAction"].EXECUTE
            and parsed.content is not None
        ):
            predicted_sql.append(parsed.content)
        elif parsed.action == symbols["AgentAction"].FINISH:
            final_answer = parsed.content
        else:
            valid = False
    return predicted_sql, final_answer, valid, parsed_rows


def task_success(symbols: dict[str, Any], session: Any) -> bool:
    return (
        session.evaluation_record.outcome == symbols["SessionEvaluationOutcome"].CORRECT
    )


def session_is_completed(symbols: dict[str, Any], session: Any) -> bool:
    return session.sample_status in {
        symbols["SampleStatus"].COMPLETED,
        symbols["SampleStatus"].AGENT_VALIDATION_FAILED,
        symbols["SampleStatus"].TASK_LIMIT_REACHED,
    }
