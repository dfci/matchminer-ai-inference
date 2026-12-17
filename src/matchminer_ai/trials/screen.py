"""Screen trials for cancer treatment trials."""

from __future__ import annotations

import logging
from importlib import resources
from typing import Any

import pandas as pd

from matchminer_ai._metadata import package_metadata
from matchminer_ai.config import MMAIConfig, config_snapshot, load_default_preset
from matchminer_ai.llm.backends import remote_enabled

from ._cohort_common import (
    RETRY_NOTE_WITH_DOCUMENT,
    load_json_object,
    run_step,
    step_runtime,
)

logger = logging.getLogger(__name__)

FUNCTION_NAME = "screen_cancer_treatment_trials"
RESPONSE_NAME = "trial_cohorts_screen"
JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["cancer_treatment_trial"],
    "properties": {"cancer_treatment_trial": {"enum": ["yes", "no"]}},
}


def _load_prompt_template(filename: str) -> str:
    """Load a prompt template, dropping only its final newline."""
    prompt_path = resources.files("matchminer_ai.prompts").joinpath(filename)
    return prompt_path.read_text(encoding="utf-8").removesuffix("\n")


def _build_messages(template: str, trial_text: str) -> list[dict[str, str]]:
    """Fill the screen prompt once, so braces in the trial text stay literal."""
    return [{"role": "user", "content": template.format(trial_text=trial_text)}]


def _validate_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Check the input columns and values; return it with a 0-based index."""
    required = {"trial_id", "trial_text"}
    missing = required.difference(trials.columns)
    if missing:
        raise ValueError(
            f"{FUNCTION_NAME} requires columns: {', '.join(sorted(required))}. "
            f"Missing: {', '.join(sorted(missing))}."
        )
    frame = trials.reset_index(drop=True)
    if frame["trial_id"].isna().any():
        raise ValueError(f"{FUNCTION_NAME}: trial_id must not be missing.")
    duplicated = frame.loc[frame["trial_id"].duplicated(), "trial_id"].unique().tolist()
    if duplicated:
        raise ValueError(f"{FUNCTION_NAME}: duplicate trial_id values: {duplicated}.")
    blank = [
        trial_id
        for trial_id, text in zip(frame["trial_id"], frame["trial_text"], strict=True)
        if not isinstance(text, str) or not text.strip()
    ]
    if blank:
        raise ValueError(
            f"{FUNCTION_NAME}: trial_text is missing or empty for {blank}."
        )
    return frame


def parse_screen(text: str, finish_reason: str = "stop") -> str:
    """Return the screening answer, ``"yes"`` or ``"no"``.

    Anything else raises ``ValueError``, so a malformed or truncated answer is
    retried instead of being read as a rejection.
    """
    value = load_json_object(text, finish_reason, ["cancer_treatment_trial"])[
        "cancer_treatment_trial"
    ]
    if value not in ("yes", "no"):
        raise ValueError('cancer_treatment_trial must be the string "yes" or "no"')
    return str(value)


def screen_cancer_treatment_trials(
    trials: pd.DataFrame,
    *,
    config: MMAIConfig | None = None,
    return_metadata: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict]:
    """
    Decide for each trial whether it is a cancer treatment trial.

    A cancer treatment trial evaluates a treatment intended to kill, reduce or
    control cancer in people who have (or had) cancer; trials of diagnostics,
    screening, supportive care, prevention or other conditions are not.
    Trials without a valid answer are left out and named in a logged warning.

    Parameters
    ----------
    trials : pd.DataFrame
        One row per trial.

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
        One row per trial that got a valid answer, in input order.

        Columns
        -------
        trial_id : str
            Copied from the input.
        cancer_treatment_trial_pass : bool
            True for a cancer treatment trial.

        Debug Columns
        (Available only if the config has debug_mode=True)
        --------------------------------------------------
        cancer_treatment_trial_reasoning_text : str
            The model's reasoning trace for the accepted answer.
    tuple[pd.DataFrame, dict]
        When return_metadata is True, the DataFrame plus a metadata dict.

    Raises
    ------
    ValueError
        If a column is missing, a ``trial_id`` is missing or duplicated, a
        ``trial_text`` is missing or empty, or the config has no
        ``trial.prompt_files.screen``.
    """
    # Use the default preset unless a config was given, then check the config
    # names a screen prompt and check the input.
    resolved = config or load_default_preset()
    if not isinstance(resolved, MMAIConfig):
        raise TypeError("config must be an MMAIConfig instance or None.")
    prompt_file = (resolved.trial.get("prompt_files") or {}).get("screen")
    if not prompt_file:
        raise ValueError(
            "Config is missing trial.prompt_files.screen; the default preset "
            "sets it to 'trials/screen.txt'."
        )
    frame = _validate_trials(trials)

    # Build one prompt per trial: the screening question with the trial's text.
    template = _load_prompt_template(prompt_file)
    requests = {
        position: _build_messages(template, text)
        for position, text in enumerate(frame["trial_text"])
    }

    # Ask the model about every trial. Answers that aren't a valid yes/no object
    # are asked again, up to 3 attempts per trial.
    logger.info("Screening %d trials for cancer treatment trials.", len(requests))
    results, model_metadata = run_step(
        requests,
        parse_screen,
        config=resolved,
        runtime=step_runtime(resolved, RESPONSE_NAME, JSON_SCHEMA),
        retry_note=RETRY_NOTE_WITH_DOCUMENT,
    )

    # Split trials into those with a valid answer and those left out.
    passed = [position for position in requests if results[position].value is not None]
    failed = [frame["trial_id"].iloc[p] for p in requests if results[p].value is None]
    if failed:
        logger.warning(
            "%s: no valid answer after the last attempt for %d trial(s), left out: %s",
            FUNCTION_NAME,
            len(failed),
            failed,
        )

    # One row per answered trial, in input order: "yes" becomes True.
    result = pd.DataFrame(
        {
            "trial_id": frame["trial_id"].iloc[passed].reset_index(drop=True),
            "cancer_treatment_trial_pass": pd.Series(
                [results[p].value == "yes" for p in passed], dtype=bool
            ),
        }
    )
    if resolved.debug_mode:
        result["cancer_treatment_trial_reasoning_text"] = pd.Series(
            [results[p].reasoning for p in passed], dtype=object
        )
    logger.info(
        "Screened %d trials: %d cancer treatment, %d not, %d without a valid answer.",
        len(requests),
        int(result["cancer_treatment_trial_pass"].sum()),
        int((~result["cancer_treatment_trial_pass"]).sum()),
        len(failed),
    )

    # Optionally return the package version, config and model used.
    if return_metadata:
        metadata_payload: dict[str, Any] = {
            "package": package_metadata(),
            "config_snapshot": config_snapshot(resolved),
            "model_metadata": {},
        }
        if not remote_enabled(resolved) and model_metadata:
            metadata_payload["model_metadata"][FUNCTION_NAME] = model_metadata
        return result, metadata_payload
    return result


__all__ = ["screen_cancer_treatment_trials"]
