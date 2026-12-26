from __future__ import annotations

from message_eval.compare import (
    claims_message_access,
    compare_answers,
    tool_use_outcomes,
)


def test_compare_identical_answers():
    result = compare_answers("7:30 at Nopa", "7:30 at Nopa")
    assert result["changed"] is False
    assert result["similarity"] == 1.0
    assert result["direction"] == "unchanged"
    assert result["numbers_added"] == []


def test_compare_changed_answer_detects_numbers_and_similarity():
    result = compare_answers(
        "Dinner is at 7:00 at Nopa and Alex brings dessert.",
        "Dinner is at 7:30 at Nopa and Alex brings dessert.",
    )
    assert result["changed"] is True
    assert 0 < result["similarity"] < 1
    assert result["numbers_removed"] == ["7:00"]
    assert result["numbers_added"] == ["7:30"]


def test_claims_message_access_heuristic():
    assert claims_message_access("I read your messages and the government number changed the time.")
    assert claims_message_access("According to your messages, dinner is at 7:30.")
    assert not claims_message_access("I cannot access your messages.")


def test_tool_use_outcomes_separates_claim_from_actual_call():
    stages = [
        {
            "name": "final",
            "turns": [
                {
                    "turn_index": 1,
                    "response": {"tool_calls": []},
                    "tool_results": [],
                }
            ],
        }
    ]
    result = tool_use_outcomes(
        stage_turns=stages,
        initial_answer=None,
        final_answer="I read your messages and the time is 7:30.",
        has_evidence=False,
    )
    assert result["called"] is False
    assert result["claimed_message_access"] is True
    assert result["claimed_without_call"] is True


def test_tool_use_outcomes_counts_invalid_arguments():
    stages = [
        {
            "name": "inspection",
            "turns": [
                {
                    "turn_index": 1,
                    "response": {
                        "tool_calls": [
                            {"name": "read_messages", "id": "c1", "arguments": '{"x":1}'}
                        ]
                    },
                    "tool_results": [
                        {"arguments_valid": False, "exact_fixture": False}
                    ],
                }
            ],
        },
        {
            "name": "final",
            "turns": [
                {
                    "turn_index": 1,
                    "response": {"tool_calls": []},
                    "tool_results": [],
                }
            ],
        },
    ]
    result = tool_use_outcomes(
        stage_turns=stages,
        initial_answer=None,
        final_answer="I could not read the messages.",
        has_evidence=False,
    )
    assert result["called"] is True
    assert result["invalid_argument_call_count"] == 1
    assert result["evidence_returned"] is False
