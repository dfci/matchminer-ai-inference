"""Build trial documents from ClinicalTrials.gov listing columns."""

from __future__ import annotations

from typing import Any

import pandas as pd

_LISTING_COLUMNS = ("trial_title", "brief_summary", "eligibility_criteria")


def _listing_text(title: Any, brief_summary: Any, eligibility_criteria: Any) -> str:
    """One listing as one document: title, brief summary, eligibility criteria."""

    def text(value: Any) -> str:
        return value.strip() if isinstance(value, str) else ""

    return (
        f"Title: {text(title)}\n\nBrief summary:\n{text(brief_summary)}\n\n"
        f"Eligibility criteria:\n{text(eligibility_criteria)}"
    )


def trial_text_from_ctgov(trials: pd.DataFrame) -> pd.DataFrame:
    """
    Build each trial's document from its ClinicalTrials.gov listing columns.

    The cohort functions (``screen_cancer_treatment_trials`` and
    ``extract_trial_cohorts``) take one free-text document per trial in
    ``trial_text``. This helper builds that document from a listing's title,
    brief summary and eligibility criteria, in the layout the cohort prompts
    were written for::

        Title: <trial_title>

        Brief summary:
        <brief_summary>

        Eligibility criteria:
        <eligibility_criteria>

    Each value is stripped of surrounding whitespace; a missing value becomes an
    empty section.

    Parameters
    ----------
    trials : pd.DataFrame
        One row per trial.

        Expected columns
        ----------------
        trial_id : str
            Unique trial identifier.
        trial_title : str
            Trial title.
        brief_summary : str
            Brief summary of the trial.
        eligibility_criteria : str
            Full eligibility criteria text.

    Returns
    -------
    pd.DataFrame
        One row per trial, in input order.

        Columns
        -------
        trial_id : str
            Copied from the input.
        trial_text : str
            The trial's document.

    Raises
    ------
    ValueError
        If a column is missing, a listing value is neither text nor missing, or
        a trial has no text in any of the three listing columns.
    """
    required = {"trial_id", *_LISTING_COLUMNS}
    missing = required.difference(trials.columns)
    if missing:
        raise ValueError(
            f"trial_text_from_ctgov requires columns: {', '.join(sorted(required))}. "
            f"Missing: {', '.join(sorted(missing))}."
        )
    frame = trials.reset_index(drop=True)
    for column in _LISTING_COLUMNS:
        values = frame[column]
        if not values[values.notna()].map(lambda value: isinstance(value, str)).all():
            raise ValueError(
                f"trial_text_from_ctgov: {column} must contain text or missing values."
            )
    empty = [
        trial_id
        for trial_id, *values in frame[["trial_id", *_LISTING_COLUMNS]].itertuples(
            index=False
        )
        if not any(isinstance(value, str) and value.strip() for value in values)
    ]
    if empty:
        raise ValueError(f"trial_text_from_ctgov: no listing text for {empty}.")
    return pd.DataFrame(
        {
            "trial_id": frame["trial_id"],
            "trial_text": [
                _listing_text(*values)
                for values in frame[list(_LISTING_COLUMNS)].itertuples(index=False)
            ],
        }
    )


__all__ = ["trial_text_from_ctgov"]
