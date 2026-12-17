"""Tests for the ct.gov helper, the shared cohort core, and trial screening."""

import json
import logging

import pandas as pd
import pytest

from matchminer_ai.config import load_default_preset
from matchminer_ai.llm.backends import LLMGenerationResult
from matchminer_ai.trials import screen_cancer_treatment_trials, trial_text_from_ctgov
from matchminer_ai.trials._cohort_common import (
    load_json_object,
    step_runtime,
)
from matchminer_ai.trials.screen import JSON_SCHEMA, parse_screen

YES = '{"cancer_treatment_trial": "yes"}'
NO = '{"cancer_treatment_trial": "no"}'


class _MockCohortBackend:
    """LLM backend that answers by trial text and records every call."""

    def __init__(self, answers, model_metadata=None):
        """Store answers as {text in the prompt: [answer, ...]}; the last repeats.

        An answer is a string, or an (answer, finish_reason) pair.
        """
        self.answers = {key: list(values) for key, values in answers.items()}
        self.model_metadata = model_metadata or {}
        self.calls = []

    def _answer(self, prompt):
        """Return the next answer, finish reason and reasoning for one prompt."""
        messages = prompt.messages or [{"content": prompt.prompt_text}]
        key = next(key for key in self.answers if key in messages[0]["content"])
        queue = self.answers[key]
        value = queue.pop(0) if len(queue) > 1 else queue[0]
        answer, finish = value if isinstance(value, tuple) else (value, "stop")
        return answer, finish, f"{key}, attempt {len(messages)}"

    def generate_llm_outputs(self, *, prompt_list, llm_config, **kwargs):
        """Record the call and answer every prompt."""
        self.calls.append((prompt_list, llm_config))
        answers = [self._answer(prompt) for prompt in prompt_list]
        return LLMGenerationResult(
            final_outputs=[answer for answer, _, _ in answers],
            finish_reasons=[finish for _, finish, _ in answers],
            reasoning_outputs=[reasoning for _, _, reasoning in answers],
            raw_outputs=[],
            model_metadata=dict(self.model_metadata),
        )


def _mock_backend(monkeypatch, answers, model_metadata=None):
    """Route the cohort functions' LLM calls to a mock backend."""
    backend = _MockCohortBackend(answers, model_metadata)
    monkeypatch.setattr(
        "matchminer_ai.trials._cohort_common.get_llm_backend", lambda config: backend
    )
    return backend


def _remote_config():
    """Default preset with remote inference on, so no tokenizer is needed."""
    config = load_default_preset()
    config.remote["enabled"] = True
    return config


def _trials(*rows):
    """Build screening input from (trial_id, trial_text) pairs."""
    return pd.DataFrame(rows, columns=["trial_id", "trial_text"])


def test_trial_text_from_ctgov_builds_the_trial_document():
    """Build each trial's document in the cohort layout, with a fresh index."""
    listings = pd.DataFrame(
        [
            {
                "trial_id": "T1",
                "trial_title": "  A trial ",
                "brief_summary": None,
                "eligibility_criteria": "Inclusion:\n  Adults.\n",
            },
            {
                "trial_id": "T2",
                "trial_title": "Another {x} trial",
                "brief_summary": "Treats cancer.",
                "eligibility_criteria": "Exclusion:\n  None.",
            },
        ],
        index=[7, 3],
    )

    result = trial_text_from_ctgov(listings)

    assert list(result.columns) == ["trial_id", "trial_text"]
    assert result.index.tolist() == [0, 1]
    assert result.trial_text.tolist() == [
        "Title: A trial\n\nBrief summary:\n\n\nEligibility criteria:\nInclusion:\n  Adults.",
        (
            "Title: Another {x} trial\n\nBrief summary:\nTreats cancer.\n\n"
            "Eligibility criteria:\nExclusion:\n  None."
        ),
    ]


def test_trial_text_from_ctgov_validates_its_input():
    """Reject missing columns, non-text values, and trials with no listing text."""
    columns = ["trial_id", "trial_title", "brief_summary", "eligibility_criteria"]
    with pytest.raises(ValueError, match="Missing: brief_summary"):
        trial_text_from_ctgov(pd.DataFrame(columns=["trial_id", "trial_title"]))
    with pytest.raises(ValueError, match="trial_title must contain text"):
        trial_text_from_ctgov(pd.DataFrame([["T1", 5, "s", "e"]], columns=columns))
    with pytest.raises(ValueError, match=r"no listing text for \['T2'\]"):
        trial_text_from_ctgov(
            pd.DataFrame([["T1", "t", "", ""], ["T2", " ", None, ""]], columns=columns)
        )


def test_load_json_object_accepts_only_the_exact_object():
    """Accept one complete JSON object with exactly the fields, in order."""
    assert load_json_object('{"a": 1}', "stop", ["a"]) == {"a": 1}
    assert load_json_object('```json\n{"a": 1}\n```', "stop", ["a"]) == {"a": 1}
    for text, finish, fields, message in [
        ('{"a": 1}', "length", ["a"], "Incomplete response: length"),
        ('Answer: ```json\n{"a": 1}\n```', "stop", ["a"], "valid JSON"),
        ('{"a": 1}\n}', "stop", ["a"], "valid JSON"),
        ('{"a": 1, "a": 2}', "stop", ["a"], "Duplicate JSON field: a"),
        ('{"a": 1, "b": 2}', "stop", ["a"], "exactly the fields"),
        ('{"b": 2, "a": 1}', "stop", ["a", "b"], "exactly the fields"),
    ]:
        with pytest.raises(ValueError, match=message):
            load_json_object(text, finish, fields)


def test_parse_screen_accepts_only_yes_or_no():
    """Read "yes" or "no"; anything else is an invalid answer, never a rejection."""
    assert parse_screen(YES) == "yes"
    assert parse_screen(f"```json\n{NO}\n```") == "no"
    for text in [
        '{"cancer_treatment_trial": "Yes"}',
        '{"cancer_treatment_trial": true}',
        '{"cancer_treatment_trial": "yes", "reason": "x"}',
        "yes",
        "",
    ]:
        with pytest.raises(ValueError):
            parse_screen(text)


def test_step_runtime_adds_the_schema_for_remote_only():
    """Constrain remote requests to the step's schema without changing the config."""
    config = _remote_config()

    remote = step_runtime(config, "trial_cohorts_screen", JSON_SCHEMA)
    config.remote["enabled"] = False
    local = step_runtime(config, "trial_cohorts_screen", JSON_SCHEMA)

    assert remote["remote"]["request_params"]["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "trial_cohorts_screen",
            "strict": True,
            "schema": JSON_SCHEMA,
        },
    }
    assert "response_format" not in json.dumps(local)
    assert "response_format" not in config.trial["remote"]["request_params"]


def test_screen_cancer_treatment_trials_lightweight_integration(monkeypatch):
    """Screen trials end to end with a mocked backend, in input order."""
    backend = _mock_backend(monkeypatch, {"Drug A": [YES], "Exercise": [NO]})
    trials = pd.DataFrame(
        {"trial_id": [101, 7], "trial_text": ["Drug A for {x} cancer", "Exercise"]},
        index=[5, 9],
    )

    result = screen_cancer_treatment_trials(trials, config=_remote_config())

    assert result.to_dict("list") == {
        "trial_id": [101, 7],
        "cancer_treatment_trial_pass": [True, False],
    }
    assert result.cancer_treatment_trial_pass.dtype == bool
    assert result.index.tolist() == [0, 1]
    prompts, llm_config = backend.calls[0]
    assert (
        "<trial_document>\nDrug A for {x} cancer\n</trial_document>"
        in (prompts[0].messages[0]["content"])
    )
    response_format = llm_config["remote"]["request_params"]["response_format"]
    assert response_format["json_schema"]["schema"] == JSON_SCHEMA


def test_screen_cancer_treatment_trials_reads_prompt_from_config(monkeypatch, tmp_path):
    """Use the screen prompt named in the config's trial prompt_files."""
    backend = _mock_backend(monkeypatch, {"Drug A": [YES]})
    prompt = tmp_path / "screen.txt"
    prompt.write_text('Custom prompt. {{"a": 1}}\n{trial_text}\n', encoding="utf-8")
    config = _remote_config()
    config.trial["prompt_files"]["screen"] = str(prompt)

    screen_cancer_treatment_trials(_trials((1, "Drug A")), config=config)

    prompts, _llm_config = backend.calls[0]
    assert prompts[0].messages[0]["content"] == 'Custom prompt. {"a": 1}\nDrug A'


@pytest.mark.parametrize("remove", ["screen", "prompt_files"])
def test_screen_cancer_treatment_trials_requires_screen_prompt_in_config(remove):
    """Name the missing config key when there's no screen prompt."""
    config = _remote_config()
    if remove == "screen":
        del config.trial["prompt_files"]["screen"]
    else:
        del config.trial["prompt_files"]

    with pytest.raises(ValueError, match=r"trial\.prompt_files\.screen"):
        screen_cancer_treatment_trials(_trials((1, "Drug A")), config=config)


def test_screen_cancer_treatment_trials_retries_invalid_answers(monkeypatch, caplog):
    """Retry invalid answers; leave out failed requests and trials that never pass."""
    backend = _mock_backend(
        monkeypatch,
        {
            "Drug A": [YES],
            "Exercise": ["not json", NO],
            "Unclear": [(NO, "length")],
            "Server down": [("ERROR: timeout", "error")],
        },
    )
    trials = _trials(
        ("T1", "Drug A"), ("T2", "Exercise"), ("T3", "Unclear"), ("T4", "Server down")
    )

    with caplog.at_level(logging.WARNING):
        result = screen_cancer_treatment_trials(trials, config=_remote_config())

    assert result.to_dict("list") == {
        "trial_id": ["T1", "T2"],
        "cancer_treatment_trial_pass": [True, False],
    }
    assert "left out: ['T3', 'T4']" in caplog.text
    # Each round retries only the answers that failed validation, up to 3 attempts.
    # A failed request (T4) has had the client's retries already and is not retried.
    assert [len(prompts) for prompts, _ in backend.calls] == [4, 2, 1]
    retry = backend.calls[1][0][0].messages
    assert retry[0] == backend.calls[0][0][1].messages[0]
    assert retry[1] == {
        "role": "user",
        "content": (
            "The preceding attempt failed validation: Response must be valid JSON: "
            "Expecting value: line 1 column 1 (char 0). Return a complete replacement "
            "JSON object following the original instructions and the full document."
        ),
    }
    # The last attempt still sends the original request plus one note.
    last = backend.calls[2][0][0].messages
    assert len(last) == 2
    assert "Incomplete response: length" in last[1]["content"]


def test_screen_cancer_treatment_trials_includes_debug_columns(monkeypatch):
    """Debug mode adds the reasoning of each trial's accepted answer."""
    answers = {"Drug A": [YES], "Exercise": ["not json", NO]}
    trials = _trials(("T1", "Drug A"), ("T2", "Exercise"))
    config = _remote_config()

    _mock_backend(monkeypatch, answers)
    default = screen_cancer_treatment_trials(trials, config=config)
    config.debug_mode = True
    _mock_backend(monkeypatch, answers)
    debug = screen_cancer_treatment_trials(trials, config=config)

    assert "cancer_treatment_trial_reasoning_text" not in default.columns
    assert debug.cancer_treatment_trial_reasoning_text.tolist() == [
        "Drug A, attempt 1",
        "Exercise, attempt 2",
    ]


def test_screen_cancer_treatment_trials_metadata_omits_remote_model(monkeypatch):
    """Report model metadata for local runs only, keyed by the function name."""
    model = {"model_name": "m", "model_sha": "abc"}
    _mock_backend(monkeypatch, {"Drug A": [YES]}, model_metadata=model)
    monkeypatch.setattr(
        "matchminer_ai.llm.prompt_rendering.build_chat_prompts",
        lambda messages_list, **kwargs: [m[-1]["content"] for m in messages_list],
    )
    config = _remote_config()

    _, remote = screen_cancer_treatment_trials(
        _trials(("T1", "Drug A")), config=config, return_metadata=True
    )
    config.remote["enabled"] = False
    _, local = screen_cancer_treatment_trials(
        _trials(("T1", "Drug A")), config=config, return_metadata=True
    )

    assert set(remote) == {"package", "config_snapshot", "model_metadata"}
    assert remote["model_metadata"] == {}
    assert local["model_metadata"] == {"screen_cancer_treatment_trials": model}


@pytest.mark.parametrize(
    ("trials", "message"),
    [
        (pd.DataFrame({"trial_id": ["T1"]}), "Missing: trial_text"),
        (_trials(("T1", "a"), ("T1", "b")), r"duplicate trial_id values: \['T1'\]"),
        (_trials(("T1", "a"), ("T2", "  ")), r"missing or empty for \['T2'\]"),
        (_trials((None, "a")), "trial_id must not be missing"),
    ],
)
def test_screen_cancer_treatment_trials_validates_its_input(
    monkeypatch, trials, message
):
    """Reject bad input before any request is sent."""
    backend = _mock_backend(monkeypatch, {})

    with pytest.raises(ValueError, match=message):
        screen_cancer_treatment_trials(trials, config=_remote_config())
    assert backend.calls == []
