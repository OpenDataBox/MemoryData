"""Shared local-first loading for official JSON benchmark files."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import tempfile

import requests


LOGGER = logging.getLogger(__name__)


def load_json_from_local_or_url(
    dataset_path: str | Path,
    official_url: str,
    *,
    timeout: int,
    dataset_name: str,
):
    """Load local JSON, or download and cache the official file when absent."""
    dataset_path = Path(dataset_path)
    if dataset_path.exists():
        with open(dataset_path, "r", encoding="utf-8") as file:
            return json.load(file)

    try:
        response = requests.get(official_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(
            f"{dataset_name} dataset path not found at {dataset_path}, and the official "
            f"dataset could not be loaded from {official_url}."
        ) from exc

    _cache_downloaded_json(dataset_path, response.content)
    return payload


def _cache_downloaded_json(dataset_path: Path, content: bytes) -> None:
    """Atomically cache validated response bytes when the destination is writable."""
    temporary_path = None
    try:
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{dataset_path.name}.",
            suffix=".tmp",
            dir=dataset_path.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "wb") as file:
            file.write(content)
        os.replace(temporary_path, dataset_path)
        temporary_path = None
    except OSError as exc:
        LOGGER.warning("Could not cache downloaded dataset at %s: %s", dataset_path, exc)
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except OSError:
                pass
