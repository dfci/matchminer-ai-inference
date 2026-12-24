"""Tests for splitting eligibility criteria into key and boilerplate criteria."""

import json
import logging

import pandas as pd
import pytest

from matchminer_ai.config import load_default_preset
from matchminer_ai.trials import split_eligibility_criteria
from matchminer_ai.trials.split import SPLIT_SCHEMA, parse_boilerplate

CRITERIA = (
    "Inclusion criteria:\nAdults with {x} cancer.\n  a. Prior platinum therapy.\n"
    "ECOG 0-1.\n\nExclusion criteria:\nAny of the following:\n"
    "  - Active hepatitis B.\n  - Prior anti-PD-1 therapy."
)


def _tag(boilerplate, criterion_type="inclusion"):
    """A split-step answer."""
    return json.dumps({"criterion_type": criterion_type, "boilerplate": boilerplate})


def _line(number, text):
    """Text found only in the prompt for one line."""
    return f"ITEM TO CLASSIFY\n[{number}] {text}"


# Every line not named in a test's answers is tagged not boilerplate.
NOT_BOILERPLATE = {"ITEM TO CLASSIFY": [_tag(False)]}


def _remote_config():
    """Default preset with remote inference on, so no tokenizer is needed."""
    config = load_default_preset()
    config.remote["enabled"] = True
    return config


def _cohorts(*rows):
    """Build split input from (trial_cohort_id, cohort_name, criteria) rows."""
    return pd.DataFrame(
        rows,
        columns=["trial_cohort_id", "cohort_name", "cohort_eligibility_criteria"],
    )


def test_parse_boilerplate_requires_both_tags():
    """Read the boilerplate tag; reject answers without a valid criterion type."""
    assert parse_boilerplate(_tag(True, "exclusion")) is True
    assert parse_boilerplate(_tag(False)) is False
    for text in [
        '{"boilerplate": true}',
        '{"criterion_type": "inclusion", "boilerplate": "yes"}',
        '{"criterion_type": "both", "boilerplate": true}',
        '{"boilerplate": true, "criterion_type": "inclusion"}',
        '{"criterion_type": "inclusion", "boilerplate": true, "why": ""}',
    ]:
        with pytest.raises(ValueError):
            parse_boilerplate(text)
    with pytest.raises(ValueError, match="Incomplete response: length"):
        parse_boilerplate(_tag(True), "length")


def test_split_eligibility_criteria_lightweight_integration(mock_cohort_backend):
    """Tag every line in one request each and sort the lines unchanged."""
    backend = mock_cohort_backend(
        {
            _line(3, "ECOG 0-1."): [_tag(True)],
            _line(5, "- Active hepatitis B."): [_tag(True, "exclusion")],
            _line(2, "Consent."): [_tag(True)],
            **NOT_BOILERPLATE,
        }
    )
    cohorts = _cohorts(
        ("T1-0", "Arm {1}", CRITERIA),
        ("T1-1", "Arm B", "Inclusion criteria:\nChildren.\nConsent."),
    ).set_axis([5, 9])

    result = split_eligibility_criteria(cohorts, config=_remote_config())

    assert result.to_dict("list") == {
        "trial_cohort_id": ["T1-0", "T1-1"],
        "cohort_key_criteria": [
            "Inclusion criteria:\nAdults with {x} cancer.\n  a. Prior platinum therapy.\n"
            "Exclusion criteria:\nAny of the following:\n  - Prior anti-PD-1 therapy.",
            "Inclusion criteria:\nChildren.",
        ],
        "cohort_boilerplate_criteria": [
            "Inclusion criteria:\nECOG 0-1.\nExclusion criteria:\n  - Active hepatitis B.",
            "Inclusion criteria:\nConsent.",
        ],
    }
    # One request per line, each showing the cohort's numbered criteria and ending
    # with its line, so a cohort's requests share everything before the line.
    ((prompts, llm_config),) = backend.calls
    assert len(prompts) == 8
    first = prompts[0].messages[0]["content"]
    fifth = prompts[4].messages[0]["content"]
    assert "<cohort_name>\nArm {1}\n</cohort_name>" in first
    assert (
        "Inclusion criteria:\n[1] Adults with {x} cancer.\n[2]   a. Prior platinum "
        "therapy.\n[3] ECOG 0-1.\nExclusion criteria:\n[4] Any of the following:\n"
        "[5]   - Active hepatitis B.\n[6]   - Prior anti-PD-1 therapy."
    ) in first
    assert fifth.endswith(_line(5, "- Active hepatitis B."))
    assert fifth.startswith(first.rsplit("ITEM TO CLASSIFY", 1)[0])
    assert llm_config["remote"]["request_params"]["response_format"]["json_schema"] == {
        "name": "trial_cohorts_deboilerplate",
        "strict": True,
        "schema": SPLIT_SCHEMA,
    }


def test_split_eligibility_criteria_keeps_unanswered_lines_as_key_criteria(
    mock_cohort_backend, caplog
):
    """Retry invalid answers; keep lines that never pass, and all-boilerplate criteria.

    A line without a valid answer counts as not boilerplate. A cohort with no key
    lines keeps its full criteria as its key criteria.
    """
    backend = mock_cohort_backend(
        {
            _line(2, "ECOG 0-1."): ["not json"],
            _line(3, "Consent."): ["not json", _tag(True)],
            "Pregnant.": [_tag(True, "exclusion")],
            **NOT_BOILERPLATE,
        }
    )
    cohorts = _cohorts(
        ("T1-0", "Arm A", "Adults.\nECOG 0-1.\nConsent."),
        ("T2-0", "All participants", "Exclusion criteria:\nPregnant."),
    )

    with caplog.at_level(logging.WARNING):
        result = split_eligibility_criteria(cohorts, config=_remote_config())

    assert result.cohort_key_criteria.tolist() == [
        "Adults.\nECOG 0-1.",
        "Exclusion criteria:\nPregnant.",
    ]
    assert result.cohort_boilerplate_criteria.tolist() == ["Consent.", ""]
    assert "kept in their key criteria: ['T1-0']" in caplog.text
    assert "kept their full criteria as key criteria: ['T2-0']" in caplog.text
    # 4 lines, then the 2 retries, then line 2's last attempt.
    assert [len(prompts) for prompts, _ in backend.calls] == [4, 2, 1]
    retry = backend.calls[1][0][0].messages
    assert retry[0] == backend.calls[0][0][1].messages[0]
    assert retry[1]["content"].startswith("The preceding attempt failed validation: ")
    assert retry[1]["content"].endswith(
        "Return a complete replacement JSON object following the original instructions."
    )


def test_split_eligibility_criteria_metadata_omits_remote_model(
    mock_cohort_backend, monkeypatch
):
    """Report model metadata for local runs only, keyed by the function name."""
    model = {"model_name": "m", "model_sha": "abc"}
    monkeypatch.setattr(
        "matchminer_ai.llm.prompt_rendering.build_chat_prompts",
        lambda messages_list, **kwargs: [m[-1]["content"] for m in messages_list],
    )
    cohorts = _cohorts(("T1-0", "Arm A", "Adults."))
    config = _remote_config()

    mock_cohort_backend(NOT_BOILERPLATE, model_metadata=model)
    _, remote = split_eligibility_criteria(cohorts, config=config, return_metadata=True)
    config.remote["enabled"] = False
    mock_cohort_backend(NOT_BOILERPLATE, model_metadata=model)
    _, local = split_eligibility_criteria(cohorts, config=config, return_metadata=True)

    assert set(remote) == {"package", "config_snapshot", "model_metadata"}
    assert remote["model_metadata"] == {}
    assert local["model_metadata"] == {"split_eligibility_criteria": model}


def test_split_eligibility_criteria_validates_its_input(mock_cohort_backend):
    """Reject bad input or a missing prompt before any request is sent."""
    backend = mock_cohort_backend(NOT_BOILERPLATE)
    config = _remote_config()

    with pytest.raises(ValueError, match="Missing: cohort_name"):
        split_eligibility_criteria(
            _cohorts(("T1-0", "Arm A", "Adults.")).drop(columns="cohort_name"),
            config=config,
        )
    with pytest.raises(
        ValueError, match=r"duplicate trial_cohort_id values: \['T1-0'\]"
    ):
        split_eligibility_criteria(
            _cohorts(("T1-0", "Arm A", "Adults."), ("T1-0", "Arm B", "Children.")),
            config=config,
        )
    with pytest.raises(ValueError, match=r"missing or empty for \['T1-1'\]"):
        split_eligibility_criteria(
            _cohorts(("T1-0", "Arm A", "Adults."), ("T1-1", "Arm B", " ")),
            config=config,
        )
    del config.trial["prompt_files"]["split"]
    with pytest.raises(ValueError, match=r"trial\.prompt_files\.split"):
        split_eligibility_criteria(
            _cohorts(("T1-0", "Arm A", "Adults.")), config=config
        )
    assert backend.calls == []
