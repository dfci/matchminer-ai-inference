# Trial Cohorts

The trial cohort functions work from one text document per trial.
`trial_text_from_ctgov` builds that document from ClinicalTrials.gov listing
columns. `screen_cancer_treatment_trials` then keeps the cancer treatment trials
for cohort extraction, and `extract_trial_cohorts` lists each trial's cohorts
with their eligibility criteria.

::: matchminer_ai.trials
    options:
      members:
        - trial_text_from_ctgov
        - screen_cancer_treatment_trials
        - extract_trial_cohorts
