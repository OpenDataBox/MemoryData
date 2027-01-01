"""MemoryData adapter for ClickHouse Loom using the Python SDK or the HTTP API."""

from __future__ import annotations

import atexit
import json
import os
import re
import threading
import time
import uuid
from typing import Any

from utils.locomo_utils import (
    build_locomo_storage_text,
    dedupe_preserve_order,
    parse_locomo_source_ids,
    strip_locomo_metadata,
)

_SDK_CLIENTS: dict[tuple, Any] = {}
_SDK_LOCK = threading.Lock()


def _shared_sdk_client(org, base_url, api_key, timeout):
    """Share one SDK connection pool across benchmark contexts."""
    try:
        from loom import SyncAgent
    except ImportError as exc:
        raise ImportError(
            "ClickHouse Loom requires the Python SDK. Install it with "
            "'python -m pip install -r methods/clickhouse_loom/requirements.txt', "
            "or set clickhouse_loom_transport: http."
        ) from exc

    key = (os.getpid(), org, base_url, api_key, timeout)
    with _SDK_LOCK:
        if key not in _SDK_CLIENTS:
            _SDK_CLIENTS[key] = SyncAgent(
                org=org,
                namespace="memorydata",
                agent="memorydata",
                base_url=base_url,
                api_key=api_key,
                timeout_s=timeout,
            )
        return _SDK_CLIENTS[key]


@atexit.register
def _close_sdk_clients():
    for key, client in list(_SDK_CLIENTS.items()):
        if key[0] == os.getpid():
            client.close()
            _SDK_CLIENTS.pop(key, None)


def _decode(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    text = value.strip()
    # Search can return a string value in its stored JSON encoding.
    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        try:
            decoded = json.loads(text)
        except ValueError:
            return text
        if isinstance(decoded, str):
            return decoded.strip()
    return text


class ClickHouseLoomAdapter:
    def __init__(
        self,
        *,
        state_path: str,
        base_url: str = "http://127.0.0.1:7777",
        api_key: str | None = None,
        org: str = "dev",
        transport: str = "sdk",
        namespace_prefix: str = "memorydata",
        dataset: str = "locomo",
        retrieve_num: int = 10,
        search_mode: str = "rrf",
        body_budget_tokens: int = 10000,
        timeout: float = 120.0,
    ) -> None:
        if transport not in ("sdk", "http"):
            raise ValueError("clickhouse_loom_transport must be 'sdk' or 'http'.")
        self.state_path = state_path
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or None
        self.org = org
        self.transport = transport
        self.retrieve_num = int(retrieve_num)
        self.search_mode = search_mode
        self.body_budget_tokens = int(body_budget_tokens)
        self.timeout = float(timeout)
        if self.retrieve_num < 1:
            raise ValueError("retrieve_num must be at least 1.")

        prefix = re.sub(
            r"[^a-z0-9]+", "-", f"{namespace_prefix}-{dataset}".lower()
        ).strip("-")[:80].strip("-") or "memorydata"
        self.namespace = f"{prefix}-{uuid.uuid4().hex[:16]}"
        self._chunks: dict[str, str] = {}
        self._keys: dict[str, list[str]] = {}
        self._count = 0

        if transport == "sdk":
            self._sdk = _shared_sdk_client(org, self.base_url, self.api_key, self.timeout)
            self._http = None
        else:
            import httpx

            self._sdk = None
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._http = httpx.Client(timeout=self.timeout, headers=headers)

    def _call(self, operation: str, body: dict[str, Any]) -> dict[str, Any]:
        payload = {
            **body,
            "org": self.org,
            "namespace": self.namespace,
            "agent": "memorydata",
            "user_id": "-",
            "session_id": "-",
        }
        if self.transport == "sdk":
            method = getattr(self._sdk.client.memory, operation.split(".", 1)[1])
            result = method(payload)
        else:
            import httpx

            result = None
            for attempt in range(3):
                try:
                    response = self._http.post(f"{self.base_url}/v1/{operation}", json=payload)
                except httpx.TransportError:
                    if attempt == 2:
                        raise
                    time.sleep(attempt + 1)
                    continue
                if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    try:
                        delay = float(response.headers.get("Retry-After", attempt + 1))
                    except ValueError:
                        delay = float(attempt + 1)
                    time.sleep(max(0.0, min(delay, 20.0)))
                    continue
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"ClickHouse Loom {operation}: HTTP {response.status_code} "
                        f"{response.text[:400]}"
                    )
                result = response.json()
                break
        if not isinstance(result, dict):
            raise RuntimeError(f"ClickHouse Loom {operation} returned an invalid response.")
        return result

    def add_chunk(self, content: str) -> None:
        raw = str(content or "")
        if not raw.strip():
            return
        key = f"chunk_{self._count + 1:05d}"
        result = self._call(
            "memory.set",
            {
                "memory_key": key,
                "memory_type": "semantic",
                "value": raw,
                "tags": ["memorydata"],
                "wait_for_verdict": True,
            },
        )
        self._count += 1
        self._chunks[key] = raw
        stored_key = str(result.get("merged_into_key") or key)
        self._keys.setdefault(stored_key, []).append(key)

    def retrieve(self, question: str) -> list[str]:
        if not self._chunks:
            return []
        result = self._call(
            "memory.search",
            {
                "query": question,
                "top_k": self.retrieve_num,
                "search_mode": self.search_mode,
                "namespace_scope": "this",
                "auto_touch": False,
                "bodies": "unit",
                "body_budget_tokens": self.body_budget_tokens,
            },
        )
        memories: list[str] = []
        for hit in result.get("results") or []:
            if hit.get("withheld") == "refused":
                continue
            namespace = hit.get("namespace")
            if namespace and namespace != self.namespace:
                raise RuntimeError(
                    f"ClickHouse Loom returned a memory from namespace {namespace!r}; "
                    f"expected {self.namespace!r}."
                )
            key = str(hit.get("memory_key") or "")
            if key not in self._keys and hit.get("parent_memory_key") in self._keys:
                key = str(hit["parent_memory_key"])
            text = _decode(
                hit.get("value") if isinstance(hit.get("value"), str) else hit.get("content_excerpt")
            )
            original_keys = self._keys.get(key, [])
            if original_keys:
                original = self._chunks[original_keys[0]]
                if hit.get("body_truncated") or not text:
                    # Recover the full stored chunk from the server.
                    stored = self._call("memory.get", {"memory_key": key})
                    if not stored.get("found"):
                        raise RuntimeError(
                            f"ClickHouse Loom memory {key!r} was not found in {self.namespace!r}."
                        )
                    value = stored.get("value")
                    text = value.strip() if isinstance(value, str) else _decode(value)
                elif not parse_locomo_source_ids(text) and parse_locomo_source_ids(original):
                    text = original
                sources = dedupe_preserve_order(
                    source
                    for original_key in original_keys
                    for source in parse_locomo_source_ids(self._chunks[original_key])
                )
                if len(original_keys) > 1 and sources:
                    text = build_locomo_storage_text(strip_locomo_metadata(text), key, sources)
            if text:
                memories.append(text)
        return memories

    def save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.state_path)), exist_ok=True)
        state = {
            "namespace": self.namespace,
            "org": self.org,
            "base_url": self.base_url,
            "count": self._count,
            "chunks": self._chunks,
            "keys": self._keys,
        }
        temporary = self.state_path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(state, file, ensure_ascii=False)
        os.replace(temporary, self.state_path)

    def load(self) -> None:
        with open(self.state_path, encoding="utf-8") as file:
            state = json.load(file)
        if state["org"] != self.org or state["base_url"] != self.base_url:
            raise RuntimeError(
                "The saved ClickHouse Loom state belongs to a different server or organization. "
                "Restore the previous settings, use a different artifact directory, "
                "or rebuild with --force."
            )
        self.namespace = state["namespace"]
        self._count = int(state["count"])
        self._chunks = dict(state["chunks"])
        self._keys = dict(state["keys"])
