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
- Fixed random seed (42) for reproducibility.
- Five-fold stratified cross-validation on the training partition only.
- Candidate selection by mean cross-validated ROC-AUC.
- One final evaluation on the holdout partition.
- The decision threshold is configurable and defaults to 0.50.

The training command records accuracy, precision, sensitivity/recall, specificity, F1, ROC-AUC, average precision and the confusion matrix. Fresh metrics are written to `reports/evaluation.json`.

## Reproducibility run (30 November 2026)

GitHub Actions successfully executed the full training workflow against the committed 768-row dataset. The selected candidate was Logistic Regression.

| Metric | Result |
|---|---:|
| Training-fold CV ROC-AUC (Logistic Regression) | 0.8444 |
| Training-fold CV ROC-AUC (Random Forest) | 0.8389 |
| Holdout accuracy | 73.38% |
| Holdout precision | 60.32% |
| Holdout recall / sensitivity | 70.37% |
| Holdout specificity | 75.00% |
| Holdout F1 | 64.96% |
| Holdout ROC-AUC | 81.26% |
| Holdout average precision | 67.27% |

The holdout confusion matrix was 75 true negatives, 25 false positives, 16 false negatives and 38 true positives (154 holdout observations). The threshold was 0.50. These results describe one seeded random split from this dataset; they are not external validation, a guarantee of future performance or evidence of clinical utility. The model scores have not been calibrated for clinical probability interpretation.

The CI run also generated the fitted Joblib pipeline and `reports/evaluation.json` as the `diabetes-model-evaluation` workflow artifact. The artifact is retained by GitHub Actions for 14 days.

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
