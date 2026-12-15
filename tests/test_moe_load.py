"""MoE load summaries expose expert/rank skew without inventing traffic."""

import pytest

from autoresearch.performance.training import summarize_load


def records():
    return [
        {"expert": 0, "rank": 0, "node": "n0", "tokens": 0},
        {"expert": 1, "rank": 0, "node": "n0", "tokens": 0},
        {"expert": 2, "rank": 1, "node": "n1", "tokens": 100},
        {"expert": 3, "rank": 1, "node": "n1", "tokens": 100},
    ]


def test_summary_computes_expert_and_rank_skew() -> None:
    result = summarize_load(records())
    assert result["experts"]["mean_tokens"] == 50
    assert result["experts"]["p95_tokens"] == 100
    assert result["experts"]["max_over_mean"] == 2
    assert result["experts"]["coefficient_of_variation"] == 1
    assert result["ranks"]["max_over_mean"] == 2
    assert result["hottest_experts"][0]["expert"] == 2
    assert result["cross_node_traffic"].startswith("unknown")


def test_all_zero_load_has_unknown_ratios() -> None:
    result = summarize_load(
        [
            {"expert": 0, "rank": 0, "node": "n0", "tokens": 0},
            {"expert": 1, "rank": 1, "node": "n0", "tokens": 0},
        ]
    )
    assert result["experts"]["coefficient_of_variation"] is None
    assert result["experts"]["max_over_mean"] is None


def test_duplicate_expert_mapping_is_rejected() -> None:
    value = records()
    value[1]["expert"] = 0
    with pytest.raises(ValueError, match="exactly one owning"):
        summarize_load(value)


def test_invalid_token_count_is_rejected() -> None:
    value = records()
    value[0]["tokens"] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        summarize_load(value)
