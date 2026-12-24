"""Split each cohort's eligibility criteria into key and boilerplate criteria."""

from __future__ import annotations

import logging
import re
from typing import Any

import pandas as pd

from matchminer_ai._metadata import package_metadata
from matchminer_ai.config import MMAIConfig, config_snapshot, load_default_preset
from matchminer_ai.llm.backends import remote_enabled

from ._cohort_common import (
    load_json_object,
    load_prompt_template,
    run_step,
    step_runtime,
)

logger = logging.getLogger(__name__)

FUNCTION_NAME = "split_eligibility_criteria"
REQUIRED_COLUMNS = ["trial_cohort_id", "cohort_name", "cohort_eligibility_criteria"]
COLUMNS = ["trial_cohort_id", "cohort_key_criteria", "cohort_boilerplate_criteria"]

CRITERION_TYPES = ("inclusion", "exclusion")
SPLIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["criterion_type", "boilerplate"],
    "properties": {
        "criterion_type": {"type": "string", "enum": list(CRITERION_TYPES)},
        "boilerplate": {"type": "boolean"},
    },
}

# Sent with a retry. The split prompt shows only the cohort's criteria, not the
# trial document.
RETRY_NOTE = (
    "The preceding attempt failed validation: {error}. Return a complete replacement "
    "JSON object following the original instructions."
)

# A line that is only an "Inclusion criteria:" or "Exclusion criteria:" heading.
HEADING = re.compile(r"\s*(inclusion|exclusion)\s+criteria\s*:?\s*", re.IGNORECASE)


def _criteria_lines(criteria: str) -> list[tuple[str, str]]:
    """Return (heading, line) for each nonblank line that isn't a heading."""
    lines, heading = [], ""
    for line in criteria.split("\n"):
        match = HEADING.fullmatch(line)
        if match:
            heading = f"{match.group(1).capitalize()} criteria:"
        elif line.strip():
            lines.append((heading, line.rstrip()))
    return lines


def _with_headings(lines: list[tuple[str, str]]) -> list[str]:
    """Lay out lines under their headings, writing a heading where it changes."""
    laid_out, current = [], None
    for heading, line in lines:
        if heading and heading != current:
            laid_out.append(heading)
        current = heading
        laid_out.append(line)
    return laid_out


def _build_messages(
    template: str, cohort_name: str, lines: list[tuple[str, str]], number: int
) -> list[dict[str, str]]:
    """Fill the prompt for line ``number`` (from 1) of a cohort's numbered criteria."""
    numbered = [
        (heading, f"[{n}] {line}") for n, (heading, line) in enumerate(lines, 1)
    ]
    content = template.format(
        cohort_name=cohort_name,
        eligibility_criteria="\n".join(_with_headings(numbered)),
        item_number=number,
        item=lines[number - 1][1].strip(),
    )
    return [{"role": "user", "content": content}]


def parse_boilerplate(text: str, finish_reason: str = "stop") -> bool:
    """Return whether a line is boilerplate; the answer must also give its type."""
    value = load_json_object(text, finish_reason, ["criterion_type", "boilerplate"])
    if value["criterion_type"] not in CRITERION_TYPES:
        raise ValueError('criterion_type must be "inclusion" or "exclusion"')
    if not isinstance(value["boilerplate"], bool):
        raise ValueError("boilerplate must be true or false")
    return value["boilerplate"]


def _validate_cohorts(cohorts: pd.DataFrame) -> pd.DataFrame:
    """Check the cohort input; return it with a 0-based index."""
    missing = set(REQUIRED_COLUMNS).difference(cohorts.columns)
    if missing:
        raise ValueError(
            f"{FUNCTION_NAME} requires columns: {', '.join(REQUIRED_COLUMNS)}. "
            f"Missing: {', '.join(sorted(missing))}."
        )
    frame = cohorts.reset_index(drop=True)
    if frame["trial_cohort_id"].isna().any():
        raise ValueError(f"{FUNCTION_NAME}: trial_cohort_id must not be missing.")
    duplicated = frame.loc[
        frame["trial_cohort_id"].duplicated(), "trial_cohort_id"
    ].unique()
    if len(duplicated):
        raise ValueError(
            f"{FUNCTION_NAME}: duplicate trial_cohort_id values: {duplicated.tolist()}."
        )
    blank = [
        cohort_id
        for cohort_id, name, criteria in zip(
            frame["trial_cohort_id"],
            frame["cohort_name"],
            frame["cohort_eligibility_criteria"],
            strict=True,
        )
        if not all(isinstance(text, str) and text.strip() for text in (name, criteria))
    ]
    if blank:
        raise ValueError(
            f"{FUNCTION_NAME}: cohort_name or cohort_eligibility_criteria is "
            f"missing or empty for {blank}."
        )
    return frame


def split_eligibility_criteria(
    cohorts: pd.DataFrame,
    *,
    config: MMAIConfig | None = None,
    return_metadata: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict]:
    """
    Split each cohort's eligibility criteria into key and boilerplate criteria.

    Boilerplate criteria are general requirements that most cancer treatment trials
    share, such as consent, performance status, organ function and contraception.
    The key criteria are the rest: what sets the cohort's population apart. A line without a valid answer stays in the key criteria and its
    cohort is named in a logged warning.

    Parameters
    ----------
    cohorts : pd.DataFrame
        One row per cohort.

        Expected columns
        ----------------
        trial_cohort_id : str
            Unique cohort identifier.
        cohort_name : str
            The cohort's name, shown to the model as context.
        cohort_eligibility_criteria : str
            The cohort's eligibility criteria, one criterion per line, under
            "Inclusion criteria:" and "Exclusion criteria:" headings.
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
        One row per input cohort, in input order.

        Columns
        -------
        trial_cohort_id : str
            Copied from the input.
        cohort_key_criteria : str
            The lines not tagged boilerplate, in their original order, under their
            headings. A cohort whose lines are all tagged boilerplate keeps its
            full criteria here and is named in a logged warning.
        cohort_boilerplate_criteria : str
            The lines tagged boilerplate, laid out the same way; ``""`` if none.
    tuple[pd.DataFrame, dict]
        When return_metadata is True, the DataFrame plus a metadata dict.

    Raises
    ------
    ValueError
        If a column is missing, a ``trial_cohort_id`` is missing or duplicated, a
        ``cohort_name`` or ``cohort_eligibility_criteria`` is missing or empty, or
        the config has no ``trial.prompt_files.split``.
    """
    # Use the default preset unless a config was given, then load the prompt the
    # config names and check the input.
    resolved = config or load_default_preset()
    if not isinstance(resolved, MMAIConfig):
        raise TypeError("config must be an MMAIConfig instance or None.")
    template = load_prompt_template(resolved, "split")
    frame = _validate_cohorts(cohorts)
    lines = [
        _criteria_lines(criteria) for criteria in frame["cohort_eligibility_criteria"]
    ]

    # Build one prompt per criteria line, showing the cohort's name and all of its
    # numbered criteria, and ask the model to tag the line. Invalid answers are
    # asked again, up to 3 attempts per line.
    requests = {
        (row, number): _build_messages(
            template, frame["cohort_name"].iloc[row], cohort_lines, number
        )
        for row, cohort_lines in enumerate(lines)
        for number in range(1, len(cohort_lines) + 1)
    }
    logger.info("Tagging %d criteria lines of %d cohorts.", len(requests), len(frame))
    tags, model_metadata = run_step(
        requests,
        parse_boilerplate,
        config=resolved,
        runtime=step_runtime(resolved, "trial_cohorts_deboilerplate", SPLIT_SCHEMA),
        retry_note=RETRY_NOTE,
    )

    # Sort each cohort's lines into key and boilerplate criteria. A line without a
    # valid answer counts as not boilerplate; a cohort with no key lines keeps its
    # full criteria as its key criteria.
    rows, unanswered, all_boilerplate = [], [], []
    for row, cohort_lines in enumerate(lines):
        cohort_id = frame["trial_cohort_id"].iloc[row]
        results = [tags[row, n] for n in range(1, len(cohort_lines) + 1)]
        if any(result.value is None for result in results):
            unanswered.append(cohort_id)
        groups: dict[bool, list[tuple[str, str]]] = {False: [], True: []}
        for line, result in zip(cohort_lines, results, strict=True):
            groups[result.value is True].append(line)
        key = "\n".join(_with_headings(groups[False]))
        boilerplate = "\n".join(_with_headings(groups[True]))
        if not key:
            all_boilerplate.append(cohort_id)
            key, boilerplate = frame["cohort_eligibility_criteria"].iloc[row], ""
        rows.append(
            {
                "trial_cohort_id": cohort_id,
                "cohort_key_criteria": key,
                "cohort_boilerplate_criteria": boilerplate,
            }
        )
    if unanswered:
        logger.warning(
            "%s: no valid answer after the last attempt for some lines of %d "
            "cohort(s), kept in their key criteria: %s",
            FUNCTION_NAME,
            len(unanswered),
            unanswered,
        )
    if all_boilerplate:
        logger.warning(
            "%s: no key criteria lines for %d cohort(s), kept their full criteria "
            "as key criteria: %s",
            FUNCTION_NAME,
            len(all_boilerplate),
            all_boilerplate,
        )
    split_criteria = pd.DataFrame(rows, columns=COLUMNS)
    logger.info("Split the criteria of %d cohorts.", len(split_criteria))

    # Optionally return the package version, config and model used.
    if return_metadata:
        metadata_payload: dict[str, Any] = {
            "package": package_metadata(),
            "config_snapshot": config_snapshot(resolved),
            "model_metadata": {},
        }
        if not remote_enabled(resolved) and model_metadata:
            metadata_payload["model_metadata"][FUNCTION_NAME] = model_metadata
        return split_criteria, metadata_payload
    return split_criteria


__all__ = ["split_eligibility_criteria"]
