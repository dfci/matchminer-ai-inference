import pandas as pd
import pytest

from matchminer_ai.config import MMAIConfig
from matchminer_ai.llm.backends import LLMGenerationResult
from matchminer_ai.trials.postprocess import _strip_numerical_prefix


TRIAL_SPACE_1 = (
    "1. Age: 18+. Sex: Any. Cancer type allowed: A. Histology allowed: Any. "
    "Cancer burden allowed: Any. Prior treatment required: None. "
    "Prior treatment excluded: None. Biomarkers required: None. "
    "Biomarkers excluded: None."
)
TRIAL_SPACE_2 = (
    "2. Age: 18+. Sex: Any. Cancer type allowed: B. Histology allowed: Any. "
    "Cancer burden allowed: Any. Prior treatment required: None. "
    "Prior treatment excluded: None. Biomarkers required: None. "
    "Biomarkers excluded: None."
)
TRIAL_SPACE_3 = (
    "3. Age: 18+. Sex: Any. Cancer type allowed: C. Histology allowed: Any. "
    "Cancer burden allowed: Any. Prior treatment required: None. "
    "Prior treatment excluded: None. Biomarkers required: None. "
    "Biomarkers excluded: None."
)
TRIAL_SPACE_4 = (
    "1. Age: 18+. Sex: Any. Cancer type allowed: D. Histology allowed: Any. "
    "Cancer burden allowed: Any. Prior treatment required: None. "
    "Prior treatment excluded: None. Biomarkers required: None. "
    "Biomarkers excluded: None."
)
BOILERPLATE_1 = "Uncontrolled brain metastases."
BOILERPLATE_2 = "History of pneumonitis."


@pytest.fixture
def default_trial_config() -> dict:
    return {
        "local": {
            "model_name": "model",
            "engine": {
                "max_model_len": 100,
                "tensor_parallel_size": 1,
                "gpu_memory_utilization": 0.9,
            },
            "generation": {
                "temperature": 0.0,
                "top_k": 1,
                "max_tokens": 10,
                "repetition_penalty": 1.0,
            },
            "chat_template_kwargs": {},
        },
        "remote": {
            "model_name": "model",
            "request_params": {"max_tokens": 10, "temperature": 0.0},
            "extra_body": {
                "top_k": 1,
                "repetition_penalty": 1.0,
            },
        },
        "prompt_files": {
            "primer": "trial.user.primer.txt",
            "question": "trial.user.question.txt",
        },
        "boilerplate_marker": "Boilerplate exclusions",
        "model_metadata_cache_dir": ".mmai_cache/model_metadata",
    }


@pytest.fixture
def default_config(default_trial_config: dict) -> MMAIConfig:
    return MMAIConfig(
        preset_name="default",
        debug_mode=False,
        trial=default_trial_config,
        patient={},
        local={},
        remote={},
        model_metadata_cache_dir=None,
        llm_match_quality={},
        llm_exclusion_criteria={},
        raw={},
        embedding={},
    )


@pytest.fixture
def mock_summarized_data() -> pd.DataFrame:
    # post llm summarization, raw LLM output
    summarized = pd.DataFrame(
        [
            {
                "trial_id": "T1",
                "trial_title": "Title 1",
                "brief_summary": "Brief 1",
                "eligibility_criteria": "Criteria 1",
                "trial_text": "Text 1",
                "trial_answer_text": (
                    f"{TRIAL_SPACE_1}\n"
                    f"{TRIAL_SPACE_2}\n"
                    f"{TRIAL_SPACE_3}\n"
                    "Boilerplate exclusions:\n"
                    f"{BOILERPLATE_1}"
                ),
            },
            {
                "trial_id": "T2",
                "trial_title": "Title 2",
                "brief_summary": "Brief 2",
                "eligibility_criteria": "Criteria 2",
                "trial_text": "Text 2",
                "trial_answer_text": (
                    f"{TRIAL_SPACE_4}\n" "Boilerplate exclusions:\n" f"{BOILERPLATE_2}"
                ),
            },
        ]
    )
    return summarized


@pytest.fixture
def expected_flattened_spaces(mock_summarized_data: pd.DataFrame) -> pd.DataFrame:
    with_summaries = mock_summarized_data.copy()
    with_summaries["space_text"] = [
        (TRIAL_SPACE_1 + "\n" + TRIAL_SPACE_2 + "\n" + TRIAL_SPACE_3).strip(),
        TRIAL_SPACE_4.strip(),
    ]
    with_summaries["boilerplate_text"] = [
        BOILERPLATE_1.strip(),
        BOILERPLATE_2.strip(),
    ]

    for_embed = with_summaries.iloc[[0, 0, 0, 1]].copy()
    for_embed["clinical_space_summary"] = [
        _strip_numerical_prefix(TRIAL_SPACE_1),
        _strip_numerical_prefix(TRIAL_SPACE_2),
        _strip_numerical_prefix(TRIAL_SPACE_3),
        _strip_numerical_prefix(TRIAL_SPACE_4),
    ]
    for_embed["clinical_space_number"] = [0, 1, 2, 0]

    return for_embed.reset_index(drop=True)


class _MockCohortBackend:
    """LLM backend that answers by prompt text and records every call."""

    def __init__(self, answers, model_metadata=None):
        """Store answers as {text in the prompt: [answer, ...]}; the last repeats.

        The first key found in a prompt's first message picks its answers. An
        answer is a string, or an (answer, finish_reason) pair.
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


@pytest.fixture
def mock_cohort_backend(monkeypatch):
    """Route the trial cohort functions' LLM calls to a mock backend.

    Returns a function that takes the answers (and optional model metadata),
    installs the mock, and returns it.
    """

    def install(answers, model_metadata=None):
        backend = _MockCohortBackend(answers, model_metadata)
        monkeypatch.setattr(
            "matchminer_ai.trials._cohort_common.get_llm_backend",
            lambda config: backend,
        )
        return backend

    return install
