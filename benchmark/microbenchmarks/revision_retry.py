"""Offline M4 control: correct answers can hide duplicate writes on retry."""

import json
from datetime import date
from pathlib import Path

from .loader import load_workload


class Store:
    """One write per session in one synthetic history."""

    def __init__(self, deduplicate):
        self.rows = []
        self.deduplicate = deduplicate

    def write(self, session_id, text):
        if self.deduplicate and any(key == session_id for key, _ in self.rows):
            return
        self.rows.append((session_id, text))

    def meeting(self):
        for _, text in reversed(self.rows):
            if text.startswith("meeting="):
                return text.removeprefix("meeting=")
        raise ValueError("No meeting in history")


def replay(history, store, failure):
    ids = history["haystack_session_ids"]
    sessions = zip(ids, history["haystack_sessions"], strict=True)
    writes = [(key, turn["content"]) for key, (turn,) in sessions]
    stops = [cp["end_session_index"] + 1 for cp in history["checkpoints"]]
    correction = stops[0] - 1
    attempts = []
    answers = []
    resume_at = []
    before = None
    cursor = 0

    # This fixture models a caller resuming at the first unacknowledged write.
    for stop in stops:
        while cursor < stop:
            session_id, text = writes[cursor]
            attempts.append(session_id)
            first_correction = cursor == correction and not resume_at
            if first_correction:
                before = store.meeting()
            if not (first_correction and failure == "before_write"):
                store.write(session_id, text)
            if first_correction and failure in ("before_write", "lost_ack"):
                resume_at.append(cursor)
                continue
            cursor += 1
        answers.append(store.meeting())

    stored_ids = [key for key, _ in store.rows]
    return {
        "attempts": attempts,
        "resume_at": resume_at,
        "stored_ids": stored_ids,
        "stored_rows": len(stored_ids),
        "duplicate_writes": len(stored_ids) - len(set(stored_ids)),
        "correction_copies": stored_ids.count(ids[correction]),
        "before": before,
        "answers": answers,
    }


def validate_fixture(history):
    ids = history["haystack_session_ids"]
    if len(set(ids)) != 10 or len(ids) != 10 or history["answer"] != "Monday":
        raise ValueError("Expected ten distinct sessions and a Monday correction")
    dates = [date.fromisoformat(day) for day in history.get("haystack_dates", [])]
    if len(dates) != 10 or dates != sorted(set(dates)):
        raise ValueError("Expected ten dates in strictly increasing order")
    if [cp["end_session_index"] for cp in history["checkpoints"]] != [5, 6, 7, 8, 9]:
        raise ValueError("Expected one read after each of sessions 6 through 10")
    texts = [turn["content"] for (turn,) in history["haystack_sessions"]]
    if len(texts) != 10 or texts[2] != texts[7]:
        raise ValueError("Sessions 3 and 8 must have identical text")
    if texts[0] != "meeting=Friday" or texts[5] != "meeting=Monday":
        raise ValueError("Session 6 must correct the meeting set in session 1")


def main():
    directory = Path(__file__).with_name("fixtures")
    (history,) = load_workload("revision_tracking", directory)
    validate_fixture(history)
    ids = history["haystack_session_ids"]
    replay_ids = ids[:6] + ids[5:]
    cases = [
        ("clean", False, 0),
        ("before_write", False, 0),
        ("lost_ack", False, 1),
        ("lost_ack", True, 0),
    ]
    for failure, deduplicate, duplicates in cases:
        result = replay(history, Store(deduplicate), failure)
        expected = {
            "attempts": ids if failure == "clean" else replay_ids,
            "resume_at": [] if failure == "clean" else [5],
            "stored_ids": replay_ids if duplicates else ids,
            "stored_rows": 10 + duplicates,
            "duplicate_writes": duplicates,
            "correction_copies": 1 + duplicates,
            "before": "Friday",
            "answers": [history["answer"]] * 5,
        }
        if result != expected:
            raise AssertionError((failure, deduplicate, expected, result))
        policy = "session_id" if deduplicate else "append"
        print(json.dumps({"case": failure, "policy": policy, **result}))


if __name__ == "__main__":
    main()
