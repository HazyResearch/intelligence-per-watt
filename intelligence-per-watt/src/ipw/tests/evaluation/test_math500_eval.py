"""Tests for MATH-500 scoring when the judge returns no verdict."""

from unittest.mock import MagicMock

import pytest

from ipw.evaluation.math500 import Math500Handler


@pytest.mark.parametrize(
    ("model_answer", "reference", "expected", "normalized_model", "normalized_reference"),
    [
        (r"\boxed{\frac{1}{3}}", r"\boxed{\frac{1}{2}}", False, "1/3", "1/2"),
        (r"\boxed{\frac{1}{2}}", r"\boxed{\frac{1}{2}}", True, "1/2", "1/2"),
        (r"First \boxed{7}, then \boxed{\sqrt{3}}.", "√3", True, "√3", "√3"),
        (r"\boxed{\{1\}}", r"\boxed{\{1\}}", True, r"\{1\}", r"\{1\}"),
        (r"\boxed{\frac{1}{2}", "1/2", False, r"\boxed{1/2", "1/2"),
        (r"\boxed{3}", "3", True, "3", "3"),
    ],
)
def test_math500_fallback_comparison_preserves_nested_boxes(
    model_answer: str,
    reference: str,
    expected: bool,
    normalized_model: str,
    normalized_reference: str,
) -> None:
    client = MagicMock()
    client.chat.return_value = "NONE"
    result, meta = Math500Handler(client=client).evaluate(
        problem="Synthetic math question",
        model_answer=model_answer,
        reference=reference,
        metadata={},
    )

    assert result is expected
    assert meta == {
        "method": "extraction_fallback",
        "extracted_model": normalized_model,
        "extracted_ref": normalized_reference,
    }
