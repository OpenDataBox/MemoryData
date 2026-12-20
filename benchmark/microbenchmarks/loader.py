"""Stream the self-contained MemoryData microbenchmark inputs."""

import json
from pathlib import Path


DEFAULT_DIR = Path(__file__).resolve().parents[2] / "datasets" / "microbenchmarks"
WORKLOADS = {
    "history_growth": ("sample_id", "turns", "questions", "checkpoints"),
    "retrieval_scaling": ("target_sample_id", "record_budget", "records", "questions"),
    "revision_tracking": ("question_id", "question", "answer", "haystack_sessions", "checkpoints"),
}


def load_workload(name: str, data_dir: str | Path = DEFAULT_DIR):
    """Yield one conversation, retrieval index or revision history at a time."""
    if name not in WORKLOADS:
        raise ValueError(f"Unknown workload {name!r}. Choose from {', '.join(WORKLOADS)}")
    path = Path(data_dir) / f"{name}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Extract MemoryData-Evaluation.zip first.")

    with path.open(encoding="utf-8") as stream:
        count = 0
        for count, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{count}: invalid JSON") from exc
            if not isinstance(row, dict) or not all(key in row for key in WORKLOADS[name]):
                raise ValueError(f"{path}:{count}: invalid {name} record")
            if name == "retrieval_scaling" and len(row["records"]) != row["record_budget"]:
                raise ValueError(f"{path}:{count}: record budget mismatch")
            yield row
        if not count:
            raise ValueError(f"Empty workload file: {path}")
