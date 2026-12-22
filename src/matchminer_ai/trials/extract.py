"""Extract each trial's cohorts and their eligibility criteria."""

from __future__ import annotations

import logging
import re
from typing import Any

import pandas as pd

from matchminer_ai._metadata import package_metadata
from matchminer_ai.config import MMAIConfig, config_snapshot, load_default_preset
from matchminer_ai.llm.backends import remote_enabled

from ._cohort_common import (
    RETRY_NOTE_WITH_DOCUMENT,
    load_json_object,
    load_prompt_template,
    run_step,
    step_runtime,
    validate_trials,
)

logger = logging.getLogger(__name__)

FUNCTION_NAME = "extract_trial_cohorts"
COLUMNS = [
    "trial_cohort_id",
    "trial_id",
    "cohort_number",
    "cohort_name",
    "cohort_eligibility_criteria",
]
DEBUG_COLUMNS = [
    "cohort_name_reasoning_text",
    "cohort_eligibility_criteria_reasoning_text",
]

# No minLength on the strings: vLLM's grammar admits no JSON escape in a
# minLength string. The parsers reject empty names and criteria instead.
LIST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["cohorts"],
    "properties": {
        "cohorts": {"type": "array", "minItems": 1, "items": {"type": "string"}}
    },
}
CRITERIA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["eligibility_criteria"],
    "properties": {"eligibility_criteria": {"type": "string"}},
}

# Under a JSON grammar, a thinking model that is still revising can only write its
# revision into the strings (for example criteria of "placeholder"), so such a
# string is treated as an invalid answer.
PLACEHOLDER = re.compile(
    r"\W*(?:placeholder|tbd|todo|to be determined|\.\.\.|…)\W*", re.IGNORECASE
)


def _build_messages(template: str, **values: str) -> list[dict[str, str]]:
    """Fill a prompt once, so braces in the trial text and names stay literal."""
    return [{"role": "user", "content": template.format(**values)}]


def _normalized(text: str) -> str:
    """Collapse whitespace and case, to compare cohort names."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def parse_cohort_list(text: str, finish_reason: str = "stop") -> list[str]:
    """Return one or more distinct, nonempty cohort names."""
    names = load_json_object(text, finish_reason, ["cohorts"])["cohorts"]
    if not isinstance(names, list) or not names:
        raise ValueError("cohorts must be a nonempty array of cohort names")
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError("Every cohort name must be a nonempty string")
    names = [name.strip() for name in names]
    if any(PLACEHOLDER.fullmatch(name) for name in names):
        raise ValueError("A cohort name is a placeholder")
    if len({_normalized(name) for name in names}) != len(names):
        raise ValueError("Cohort names must all be different")
    return names


def parse_criteria(text: str, finish_reason: str = "stop") -> str:
    """Return one cohort's nonempty eligibility criteria."""
    criteria = load_json_object(text, finish_reason, ["eligibility_criteria"])[
        "eligibility_criteria"
    ]
    if not isinstance(criteria, str) or not criteria.strip():
        raise ValueError("eligibility_criteria must be a nonempty string")
    if PLACEHOLDER.fullmatch(criteria):
        raise ValueError(
            "eligibility_criteria is a placeholder, not eligibility criteria"
        )
    return criteria.strip()


def extract_trial_cohorts(
    trials: pd.DataFrame,
    *,
    config: MMAIConfig | None = None,
    return_metadata: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict]:
    """
    List each trial's cohorts and extract each cohort's eligibility criteria.

    A cohort is a part, phase, arm or group the trial enrolls. Each cohort's
    criteria are complete and self-contained, copied word for word from the
    trial text, including criteria it shares with other cohorts. Every cohort
    gets its own row, even when two cohorts have the same criteria. Trials
    without a valid answer for their list of cohorts or for any one cohort's
    criteria are left out and named in a logged warning.

    Parameters
    ----------
    trials : pd.DataFrame
        One row per trial, usually the cancer treatment trials from
        ``screen_cancer_treatment_trials``.

        Expected columns
        ----------------
        trial_id : str
            Unique trial identifier.
        trial_text : str
            The trial's document: a ClinicalTrials.gov listing (see
            ``trial_text_from_ctgov``) or other trial text, such as a protocol
            converted to text.
    config : MMAIConfig, optional
        Package config. Uses the ``trial`` section's LLM settings. Defaults to
        the default preset.
    return_metadata : bool, optional
        When True, also return a metadata dict with the package version, the
        config snapshot, and model metadata for models loaded locally by the
        package.

    Returns
    -------
    pd.DataFrame
        One row per cohort, in input trial order and then in the order the
        cohorts were listed.

        Columns
        -------
        trial_cohort_id : str
            ``"<trial_id>-<cohort_number>"``.
        trial_id : str
            Copied from the input.
        cohort_number : int
            0-based position of the cohort within its trial.
        cohort_name : str
            Name that tells the cohort apart from the trial's other cohorts.
        cohort_eligibility_criteria : str
            The cohort's complete eligibility criteria, under "Inclusion
            criteria:" and "Exclusion criteria:" headings.

        Debug Columns
        (Available only if the config has debug_mode=True)
        --------------------------------------------------
        cohort_name_reasoning_text : str
            The model's reasoning when listing the trial's cohorts; the same on
            every row of a trial.
        cohort_eligibility_criteria_reasoning_text : str
            The model's reasoning when extracting this cohort's criteria.
    tuple[pd.DataFrame, dict]
        When return_metadata is True, the DataFrame plus a metadata dict.

    Raises
    ------
    ValueError
        If a column is missing, a ``trial_id`` is missing or duplicated, a
        ``trial_text`` is missing or empty, or the config has no
        ``trial.prompt_files.list`` or ``trial.prompt_files.criteria``.
    """
    # Use the default preset unless a config was given, then load the two prompts
    # the config names and check the input.
    resolved = config or load_default_preset()
    if not isinstance(resolved, MMAIConfig):
        raise TypeError("config must be an MMAIConfig instance or None.")
    list_template = load_prompt_template(resolved, "list")
    criteria_template = load_prompt_template(resolved, "criteria")
    frame = validate_trials(trials, FUNCTION_NAME)
    texts = frame["trial_text"].tolist()

    # Ask the model for each trial's cohort names. Answers that aren't a valid
    # list of distinct names are asked again, up to 3 attempts per trial.
    logger.info("Listing the cohorts of %d trials.", len(texts))
    listed, list_metadata = run_step(
        {
            position: _build_messages(list_template, trial_text=text)
            for position, text in enumerate(texts)
        },
        parse_cohort_list,
        config=resolved,
        runtime=step_runtime(resolved, "trial_cohorts_list", LIST_SCHEMA),
        retry_note=RETRY_NOTE_WITH_DOCUMENT,
    )
    names = {
        position: listed[position].value
        for position in range(len(texts))
        if listed[position].value is not None
    }

    # Ask for each listed cohort's criteria: the trial's text, all of its cohort
    # names, and the one cohort to extract. Invalid answers are asked again.
    criteria_requests = {}
    for position, cohort_names in names.items():
        cohort_list = "\n".join(f"- {name}" for name in cohort_names)
        for number, name in enumerate(cohort_names):
            criteria_requests[position, number] = _build_messages(
                criteria_template,
                trial_text=texts[position],
                cohort_list=cohort_list,
                cohort_name=name,
            )
    logger.info(
        "Extracting the criteria of %d cohorts in %d trials.",
        len(criteria_requests),
        len(names),
    )
    criteria, criteria_metadata = run_step(
        criteria_requests,
        parse_criteria,
        config=resolved,
        runtime=step_runtime(resolved, "trial_cohorts_criteria", CRITERIA_SCHEMA),
        retry_note=RETRY_NOTE_WITH_DOCUMENT,
    )

    # Keep a trial only if its list and every one of its cohorts got a valid
    # answer; name the others in a warning.
    kept = [
        position
        for position, cohort_names in names.items()
        if all(
            criteria[position, number].value is not None
            for number in range(len(cohort_names))
        )
    ]
    failed = [
        trial_id
        for position, trial_id in enumerate(frame["trial_id"])
        if position not in kept
    ]
    if failed:
        logger.warning(
            "%s: no valid answer after the last attempt for %d trial(s), left out: %s",
            FUNCTION_NAME,
            len(failed),
            failed,
        )

    # One row per cohort of each kept trial, in input order.
    rows = []
    for position in kept:
        trial_id = frame["trial_id"].iloc[position]
        for number, name in enumerate(names[position]):
            rows.append(
                {
                    "trial_cohort_id": f"{trial_id}-{number}",
                    "trial_id": trial_id,
                    "cohort_number": number,
                    "cohort_name": name,
                    "cohort_eligibility_criteria": criteria[position, number].value,
                    "cohort_name_reasoning_text": listed[position].reasoning,
                    "cohort_eligibility_criteria_reasoning_text": criteria[
                        position, number
                    ].reasoning,
                }
            )
    columns = COLUMNS + DEBUG_COLUMNS if resolved.debug_mode else COLUMNS
    result = pd.DataFrame(rows, columns=COLUMNS + DEBUG_COLUMNS)[columns]
    result["cohort_number"] = result["cohort_number"].astype(int)
    logger.info(
        "Extracted %d cohorts from %d trials; %d trials without a valid answer.",
        len(result),
        len(kept),
        len(failed),
    )

    # Optionally return the package version, config and model used.
    if return_metadata:
        metadata_payload: dict[str, Any] = {
            "package": package_metadata(),
            "config_snapshot": config_snapshot(resolved),
            "model_metadata": {},
        }
        model_metadata = criteria_metadata or list_metadata
        if not remote_enabled(resolved) and model_metadata:
            metadata_payload["model_metadata"][FUNCTION_NAME] = model_metadata
        return result, metadata_payload
    return result


__all__ = ["extract_trial_cohorts"]
