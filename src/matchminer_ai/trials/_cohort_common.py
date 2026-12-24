"""Shared core of the trial cohort functions.

Each cohort function checks its trial input, loads its prompts from the config,
sends one prompt per item and retries answers that fail a strict JSON contract;
these steps live here so every function applies them the same way."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Hashable
from copy import deepcopy
from dataclasses import dataclass
from importlib import resources
from typing import TYPE_CHECKING, Any, TypeVar

from matchminer_ai.llm.backends import build_llm_runtime_config, get_llm_backend
from matchminer_ai.llm.prompt_rendering import build_prompt_list

if TYPE_CHECKING:
    import pandas as pd

    from matchminer_ai.config import MMAIConfig


MAX_ATTEMPTS = 3

# Sent with a retry of a prompt that carries the whole trial document.
RETRY_NOTE_WITH_DOCUMENT = (
    "The preceding attempt failed validation: {error}. Return a complete replacement "
    "JSON object following the original instructions and the full document."
)


def load_prompt_template(config: MMAIConfig, step: str) -> str:
    """Load the prompt named by ``trial.prompt_files.<step>``, dropping its final newline."""
    filename = (config.trial.get("prompt_files") or {}).get(step)
    if not filename:
        raise ValueError(
            f"Config is missing trial.prompt_files.{step}; the default preset "
            f"sets it to 'trials/{step}.txt'."
        )
    prompt_path = resources.files("matchminer_ai.prompts").joinpath(filename)
    return prompt_path.read_text(encoding="utf-8").removesuffix("\n")


def validate_trials(trials: pd.DataFrame, function_name: str) -> pd.DataFrame:
    """Check the ``trial_id``/``trial_text`` input; return it with a 0-based index."""
    required = {"trial_id", "trial_text"}
    missing = required.difference(trials.columns)
    if missing:
        raise ValueError(
            f"{function_name} requires columns: {', '.join(sorted(required))}. "
            f"Missing: {', '.join(sorted(missing))}."
        )
    frame = trials.reset_index(drop=True)
    if frame["trial_id"].isna().any():
        raise ValueError(f"{function_name}: trial_id must not be missing.")
    duplicated = frame.loc[frame["trial_id"].duplicated(), "trial_id"].unique().tolist()
    if duplicated:
        raise ValueError(f"{function_name}: duplicate trial_id values: {duplicated}.")
    blank = [
        trial_id
        for trial_id, text in zip(frame["trial_id"], frame["trial_text"], strict=True)
        if not isinstance(text, str) or not text.strip()
    ]
    if blank:
        raise ValueError(
            f"{function_name}: trial_text is missing or empty for {blank}."
        )
    return frame


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, rejecting duplicate fields."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def unwrap_json_fence(text: Any) -> Any:
    """Remove only a complete outer JSON fence, without repairing its payload."""
    fenced = (
        re.fullmatch(
            r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```",
            text.strip(),
            flags=re.IGNORECASE | re.DOTALL,
        )
        if isinstance(text, str)
        else None
    )
    return fenced.group(1) if fenced else text


def load_json_object(
    text: str, finish_reason: str, fields: list[str]
) -> dict[str, Any]:
    """Parse an answer that must be one JSON object with exactly ``fields``, in order.

    Raises ``ValueError`` otherwise, including for a response that did not finish
    normally. JSON is never repaired.
    """
    if finish_reason != "stop":
        raise ValueError(f"Incomplete response: {finish_reason}")
    try:
        result = json.loads(unwrap_json_fence(text), object_pairs_hook=_unique_keys)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Response must be valid JSON: {exc}") from exc
    if not isinstance(result, dict) or list(result) != fields:
        raise ValueError(
            f"Response must be a JSON object with exactly the fields {fields}"
        )
    return result


def response_format(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """OpenAI-compatible ``response_format`` constraining an answer to ``schema``."""
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }


def step_runtime(
    config: MMAIConfig, response_name: str, schema: dict[str, Any]
) -> dict[str, Any]:
    """Runtime LLM config of one step, from the ``trial`` section.

    Only remote requests are constrained to the schema: vLLM's offline engine would
    apply the constraint from the first token and skip the model's reasoning.
    """
    runtime = build_llm_runtime_config("trial", deepcopy(config.trial), config=config)
    if runtime["backend_mode"] == "remote":
        params = runtime["remote"].setdefault("request_params", {})
        params["response_format"] = response_format(response_name, schema)
    return runtime


@dataclass(frozen=True)
class StepResult:
    """One request's outcome: the parsed value, or None with the last error."""

    value: Any
    reasoning: str
    error: str | None
    attempts: int


Key = TypeVar("Key", bound=Hashable)


def run_step(
    requests: dict[Key, list[dict[str, str]]],
    parse: Callable[[str, str], Any],
    *,
    config: MMAIConfig,
    runtime: dict[str, Any],
    retry_note: str,
    max_attempts: int = MAX_ATTEMPTS,
    group: Callable[[Key], Hashable] | None = None,
) -> tuple[dict[Key, StepResult], dict[str, Any]]:
    """Send each request, retrying answers that ``parse`` rejects with ``ValueError``.

    Requests go out in rounds: all first attempts, then the retries of the failed
    ones. A retry sends the original messages plus ``retry_note`` filled with the
    error. A failed request (finish reason ``"error"``) already had the remote
    client's retries, so it is not retried. With ``group``, once one request has
    failed for good, the others in its group are not retried, since the group's
    item is lost anyway. Returns a result per request key and the backend's model
    metadata.
    """
    results: dict[Key, StepResult] = {}
    model_metadata: dict[str, Any] = {}
    if not requests:
        return results, model_metadata
    backend = get_llm_backend(config)
    pending = [(key, messages, messages, 1) for key, messages in requests.items()]
    while pending:
        prompt_list = build_prompt_list(
            [messages for _key, _original, messages, _attempt in pending],
            llm_config=runtime,
        )
        generation = backend.generate_llm_outputs(
            prompt_list=prompt_list,
            llm_config=runtime,
            model_metadata_cache_dir=config.model_metadata_cache_dir,
        )
        if generation.model_metadata:
            model_metadata = dict(generation.model_metadata)
        retries = []
        for (key, original, _messages, attempt), answer, reasoning, finish in zip(
            pending,
            generation.final_outputs,
            generation.reasoning_outputs,
            generation.finish_reasons,
            strict=True,
        ):
            try:
                value = parse(answer, str(finish))
            except ValueError as exc:
                if attempt < max_attempts and finish != "error":
                    note = {"role": "user", "content": retry_note.format(error=exc)}
                    retries.append((key, original, [*original, note], attempt + 1))
                else:
                    results[key] = StepResult(None, reasoning or "", str(exc), attempt)
                continue
            results[key] = StepResult(value, reasoning or "", None, attempt)
        lost = (
            {group(k) for k, r in results.items() if r.value is None}
            if group
            else set()
        )
        pending = []
        for retry in retries:
            if group is not None and group(retry[0]) in lost:
                error = "Not retried: another request in its group failed"
                results[retry[0]] = StepResult(None, "", error, retry[3] - 1)
            else:
                pending.append(retry)
    return results, model_metadata
