"""Tests for trial cohort extraction."""

import json
import logging

import pandas as pd
import pytest

from matchminer_ai.config import load_default_preset
from matchminer_ai.trials import extract_trial_cohorts
from matchminer_ai.trials.extract import (
    CRITERIA_SCHEMA,
    LIST_SCHEMA,
    parse_cohort_list,
    parse_criteria,
)


def _cohorts(*names):
    """A list-step answer."""
    return json.dumps({"cohorts": list(names)})


def _criteria(text):
    """A criteria-step answer."""
    return json.dumps({"eligibility_criteria": text})


def _target(name):
    """Text found only in the criteria prompt for one cohort."""
    return f"Extract the complete eligibility criteria of this cohort only: {name}"


def _remote_config():
    """Default preset with remote inference on, so no tokenizer is needed."""
    config = load_default_preset()
    config.remote["enabled"] = True
    return config


def _trials(*rows):
    """Build extraction input from (trial_id, trial_text) pairs."""
    return pd.DataFrame(rows, columns=["trial_id", "trial_text"])


def test_parse_cohort_list_accepts_only_distinct_names():
    """Read one or more distinct, nonempty names; reject anything else."""
    assert parse_cohort_list(_cohorts(" Arm A ", "Arm B")) == ["Arm A", "Arm B"]
    for text in [
        _cohorts(),
        _cohorts("Arm A", " "),
        _cohorts("Arm A", "arm  a"),
        _cohorts("Arm A", "TBD"),
        json.dumps({"cohorts": "Arm A"}),
        json.dumps({"cohorts": ["Arm A"], "notes": ""}),
    ]:
        with pytest.raises(ValueError):
            parse_cohort_list(text)


def test_parse_criteria_rejects_empty_and_placeholder_criteria():
    """Read nonempty criteria, trimmed; empty or placeholder criteria are invalid."""
    assert parse_criteria(_criteria("\nInclusion criteria:\nAdults.\n")) == (
        "Inclusion criteria:\nAdults."
    )
    for text in [_criteria("  "), _criteria("placeholder"), _criteria("..."), "{}"]:
        with pytest.raises(ValueError):
            parse_criteria(text)


def test_extract_trial_cohorts_lightweight_integration(mock_cohort_backend):
    """Extract every cohort end to end, keeping cohorts with identical criteria."""
    backend = mock_cohort_backend(
        {
            _target("Arm A"): [_criteria("Inclusion criteria:\nAdults.")],
            _target("Arm B"): [_criteria("Inclusion criteria:\nAdults.")],
            _target("All participants"): [_criteria("Inclusion criteria:\nAny.")],
            "Drug A": [_cohorts("Arm A", "Arm B")],
            "Drug B": [_cohorts("All participants")],
        }
    )
    trials = pd.DataFrame(
        {"trial_id": [101, 7], "trial_text": ["Drug A for {x} cancer", "Drug B"]},
        index=[5, 9],
    )

    result = extract_trial_cohorts(trials, config=_remote_config())

    assert result.to_dict("list") == {
        "trial_cohort_id": ["101-0", "101-1", "7-0"],
        "trial_id": [101, 101, 7],
        "cohort_number": [0, 1, 0],
        "cohort_name": ["Arm A", "Arm B", "All participants"],
        "cohort_eligibility_criteria": [
            "Inclusion criteria:\nAdults.",
            "Inclusion criteria:\nAdults.",
            "Inclusion criteria:\nAny.",
        ],
    }
    # One list request per trial, then one criteria request per cohort.
    (list_prompts, list_config), (criteria_prompts, criteria_config) = backend.calls
    assert len(list_prompts) == 2
    assert len(criteria_prompts) == 3
    assert (
        "<trial_document>\nDrug A for {x} cancer\n</trial_document>"
        in list_prompts[0].messages[0]["content"]
    )
    assert (
        criteria_prompts[1]
        .messages[0]["content"]
        .endswith("The trial's cohorts:\n- Arm A\n- Arm B\n\n" + _target("Arm B"))
    )
    assert list_config["remote"]["request_params"]["response_format"][
        "json_schema"
    ] == {"name": "trial_cohorts_list", "strict": True, "schema": LIST_SCHEMA}
    assert criteria_config["remote"]["request_params"]["response_format"][
        "json_schema"
    ] == {"name": "trial_cohorts_criteria", "strict": True, "schema": CRITERIA_SCHEMA}


def test_extract_trial_cohorts_retries_and_leaves_out_failed_trials(
    mock_cohort_backend, caplog
):
    """Retry invalid answers; leave out a trial whose list or any cohort never passes.

    Once one of a trial's cohorts fails for good, its other cohorts aren't retried.
    """
    backend = mock_cohort_backend(
        {
            _target("Arm A"): ["not json", _criteria("A criteria")],
            _target("Arm B"): [_criteria("B criteria")],
            _target("Arm C"): [_criteria("C criteria")],
            _target("Arm D"): [_criteria("placeholder")],
            _target("Arm F"): [("ERROR: timeout", "error")],
            _target("Arm G"): ["not json", _criteria("G criteria")],
            "Drug A": [_cohorts("Arm A", "Arm A"), _cohorts("Arm A", "Arm B")],
            "Drug B": [_cohorts("Arm C", "Arm D")],
            "Drug C": [(_cohorts("Arm E"), "length")],
            "Drug D": [_cohorts("Arm F", "Arm G")],
        }
    )
    trials = _trials(
        ("T1", "Drug A"), ("T2", "Drug B"), ("T3", "Drug C"), ("T4", "Drug D")
    )

    with caplog.at_level(logging.WARNING):
        result = extract_trial_cohorts(trials, config=_remote_config())

    assert result.trial_cohort_id.tolist() == ["T1-0", "T1-1"]
    assert result.cohort_eligibility_criteria.tolist() == ["A criteria", "B criteria"]
    assert "left out: ['T2', 'T3', 'T4']" in caplog.text
    # List rounds (4 trials, then 2 retries, then T3's last attempt), then criteria
    # rounds (6 cohorts, then retries of Arm A and Arm D, then Arm D's last). Arm G
    # isn't retried: Arm F's failed request already lost T4.
    assert [len(prompts) for prompts, _ in backend.calls] == [4, 2, 1, 6, 2, 1]
    list_retry = backend.calls[1][0][0].messages
    assert list_retry[0] == backend.calls[0][0][0].messages[0]
    assert list_retry[1] == {
        "role": "user",
        "content": (
            "The preceding attempt failed validation: Cohort names must all be "
            "different. Return a complete replacement JSON object following the "
            "original instructions and the full document."
        ),
    }
    criteria_retry = backend.calls[4][0][1].messages
    assert criteria_retry[0] == backend.calls[3][0][3].messages[0]
    assert "is a placeholder" in criteria_retry[1]["content"]


def test_extract_trial_cohorts_includes_debug_columns(mock_cohort_backend):
    """Debug mode adds the reasoning of the accepted list and criteria answers."""
    answers = {
        _target("Arm A"): ["not json", _criteria("A criteria")],
        _target("Arm B"): [_criteria("B criteria")],
        "Drug A": [_cohorts("Arm A", "Arm B")],
    }
    trials = _trials(("T1", "Drug A"))
    config = _remote_config()

    mock_cohort_backend(answers)
    default = extract_trial_cohorts(trials, config=config)
    config.debug_mode = True
    mock_cohort_backend(answers)
    debug = extract_trial_cohorts(trials, config=config)

    assert "cohort_name_reasoning_text" not in default.columns
    assert debug.cohort_name_reasoning_text.tolist() == [
        "Drug A, attempt 1",
        "Drug A, attempt 1",
    ]
    assert debug.cohort_eligibility_criteria_reasoning_text.tolist() == [
        f"{_target('Arm A')}, attempt 2",
        f"{_target('Arm B')}, attempt 1",
    ]


def test_extract_trial_cohorts_metadata_omits_remote_model(
    mock_cohort_backend, monkeypatch
):
    """Report model metadata for local runs only, keyed by the function name."""
    model = {"model_name": "m", "model_sha": "abc"}
    answers = {_target("Arm A"): [_criteria("A")], "Drug A": [_cohorts("Arm A")]}
    monkeypatch.setattr(
        "matchminer_ai.llm.prompt_rendering.build_chat_prompts",
        lambda messages_list, **kwargs: [m[-1]["content"] for m in messages_list],
    )
    config = _remote_config()

    mock_cohort_backend(answers, model_metadata=model)
    _, remote = extract_trial_cohorts(
        _trials(("T1", "Drug A")), config=config, return_metadata=True
    )
    config.remote["enabled"] = False
    mock_cohort_backend(answers, model_metadata=model)
    _, local = extract_trial_cohorts(
        _trials(("T1", "Drug A")), config=config, return_metadata=True
    )

    assert set(remote) == {"package", "config_snapshot", "model_metadata"}
    assert remote["model_metadata"] == {}
    assert local["model_metadata"] == {"extract_trial_cohorts": model}


@pytest.mark.parametrize("step", ["list", "criteria"])
def test_extract_trial_cohorts_requires_prompts_in_config(step):
    """Name the missing config key when a prompt isn't set."""
    config = _remote_config()
    del config.trial["prompt_files"][step]

    with pytest.raises(ValueError, match=rf"trial\.prompt_files\.{step}"):
        extract_trial_cohorts(_trials(("T1", "Drug A")), config=config)


def test_extract_trial_cohorts_validates_its_input(mock_cohort_backend):
    """Reject bad input before any request is sent."""
    backend = mock_cohort_backend({})

    with pytest.raises(ValueError, match=r"duplicate trial_id values: \['T1'\]"):
        extract_trial_cohorts(
            _trials(("T1", "a"), ("T1", "b")), config=_remote_config()
        )
    assert backend.calls == []
