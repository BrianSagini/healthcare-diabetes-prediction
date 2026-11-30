# Model card

## Model overview

This repository trains and compares two tabular binary-classification baselines:

- Logistic Regression with median imputation, standard scaling and class weighting.
- Random Forest with median imputation and class weighting.

The complete fitted preprocessing and estimator pipeline is serialized with Joblib.

## Intended use

Educational research, portfolio demonstration and experimentation with tabular classification workflows.

## Out-of-scope use

The model is not approved or validated for diagnosis, treatment, triage, clinical decision support, insurance decisions, employment decisions or other high-impact decisions about individuals.

## Training and evaluation

- Stratified 80/20 train/holdout split.
- Fixed random seed for reproducibility.
- Five-fold stratified cross-validation on the training partition only.
- Candidate selection by mean cross-validated ROC-AUC.
- One final evaluation on the holdout partition.
- The decision threshold is configurable and defaults to 0.50.

The training command records accuracy, precision, sensitivity/recall, specificity, F1, ROC-AUC, average precision and the confusion matrix. Fresh metrics are written to `reports/evaluation.json`.

## Limitations

- Only 768 observations are available.
- The source population is narrow and not representative of all populations.
- Dataset labels and measurements may contain historical collection and measurement limitations.
- A random holdout from the same small dataset is not external validation.
- Class weighting and threshold choice affect the balance of false positives and false negatives.
- Feature importance or model scores do not establish causation.
- No calibration, prospective validation, external cohort validation or clinical utility study has been completed.

## Fairness and subgroup evaluation

No fairness or subgroup performance claim is made. Before any real-world evaluation, performance should be assessed on representative, independently collected cohorts and relevant subgroups, with qualified clinical and statistical oversight.

## Human oversight

Any future clinical research use must be supervised by appropriately qualified professionals. A model output must not independently trigger diagnosis or treatment.

## Versioning

The training report records the dataset SHA-256 digest, selected algorithm, cross-validation scores, threshold and holdout metrics to support reproducibility.
