"""Tests for evaluation/mcq.py — reading the extractor's answer letter."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ipw.evaluation.mcq import _parse_choice_letter
from ipw.evaluation.mmlu_pro import MMLUProHandler

A_TO_J = "ABCDEFGHIJ"  # MMLU-Pro has up to 10 options


class TestParseChoiceLetter:
    @pytest.mark.parametrize(
        "reply",
        ["C", "c", "C.", " C\n", "(C)", "c)", "**C**", "'C'", '"C"', "- C", "1. C", "C. Paris", "C\nE"],
    )
    def test_letter_first(self, reply: str) -> None:
        assert _parse_choice_letter(reply, A_TO_J) == "C"

    @pytest.mark.parametrize(
        "reply",
        [
            "The answer is C",
            "The answer is: C",
            "the answer is c",
            "Answer: C",
            "**Answer:** C",
            "The final answer letter is C.",
            "The final answer letter is: C",
            "The correct answer is C. Paris",
            "Final answer letter: (C)",
            "I will extract the final answer letter.\n\nFinal answer letter: C",
        ],
    )
    def test_letter_after_answer(self, reply: str) -> None:
        assert _parse_choice_letter(reply, A_TO_J) == "C"

    @pytest.mark.parametrize(
        "reply",
        [
            "NONE",
            "",
            "Answer: None",
            "Answer: N/A",
            "I'll extract the answer letter.",
            "I think it is the third one",
            "The answer is a function of x",
        ],
    )
    def test_no_letter(self, reply: str) -> None:
        assert _parse_choice_letter(reply, A_TO_J) is None

    def test_letter_outside_options_rejected(self) -> None:
        assert _parse_choice_letter("E", "ABCD") is None
        assert _parse_choice_letter("Answer: E", "ABCD") is None


def test_handler_scores_extracted_letter() -> None:
    client = MagicMock()
    client.chat.return_value = "The final answer letter is C."
    handler = MMLUProHandler(client=client)
    is_correct, meta = handler.evaluate(
        problem="Q?", reference="C", model_answer="...", metadata={"options": list("wxyz")}
    )
    assert is_correct is True
    assert meta["candidate_letter"] == "C"
