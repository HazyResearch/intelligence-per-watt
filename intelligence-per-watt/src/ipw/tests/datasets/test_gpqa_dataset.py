from __future__ import annotations

import re
from typing import Any, Iterable, MutableMapping

import pytest

from ipw.datasets.gpqa import GPQADataset


class _FakeDataset(list):
    def to_list(self) -> list[MutableMapping[str, Any]]:
        return list(self)


def _rows(n: int) -> list[MutableMapping[str, Any]]:
    return [
        {
            "Question": f"Question number {i}?",
            "Correct Answer": f"right {i}",
            "Incorrect Answer 1": f"wrong {i}a",
            "Incorrect Answer 2": f"wrong {i}b",
            "Incorrect Answer 3": f"wrong {i}c",
            "Subdomain": "Physics",
        }
        for i in range(n)
    ]


def _patch_load(rows: Iterable[MutableMapping[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeDataset(rows)  # type: ignore[arg-type]
    monkeypatch.setattr("ipw.datasets.gpqa.load_dataset", lambda *a, **k: fake)


def _letter_of(problem: str, text: str) -> str:
    match = re.search(rf"^([A-D])\. {re.escape(text)}$", problem, flags=re.MULTILINE)
    assert match, f"{text!r} not listed as an option"
    return match.group(1)


def test_gpqa_correct_answer_is_not_always_option_a(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(40)
    _patch_load(rows, monkeypatch)

    records = list(GPQADataset().iter_records())

    letters = [_letter_of(r.problem, f"right {i}") for i, r in enumerate(records)]
    # A model that always answers "A" must not score 100%.
    assert letters.count("A") < len(letters)
    assert len(set(letters)) == 4


def test_gpqa_reference_matches_the_shuffled_option(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_load(_rows(20), monkeypatch)

    for i, record in enumerate(GPQADataset().iter_records()):
        letter = _letter_of(record.problem, f"right {i}")
        assert record.answer == f"{letter}. right {i}"
        assert record.dataset_metadata["correct_option"] == letter
        for wrong in ("a", "b", "c"):
            _letter_of(record.problem, f"wrong {i}{wrong}")


def test_gpqa_option_order_is_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_load(_rows(10), monkeypatch)
    first = [r.problem for r in GPQADataset().iter_records()]
    second = [r.problem for r in GPQADataset().iter_records()]
    assert first == second
