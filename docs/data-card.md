# Data card

## Dataset summary

| Item | Description |
|---|---|
| File | `data/raw/diabetes.csv` |
| Observations | 768 |
| Input features | 8 |
| Target | `Outcome` |
| Task | Binary classification |
| Data type | Tabular clinical and demographic variables |

## Features

| Field | Meaning |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skin-fold thickness |
| Insulin | 2-hour serum insulin |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |
| Outcome | Dataset label: 0 or 1 |

## Data quality considerations

The original file has no conventional nulls, but zero values occur in several clinical measurement columns. In this project, zero is treated as a missing-value sentinel for Glucose, BloodPressure, SkinThickness, Insulin and BMI. It is not treated as missing for Pregnancies.

The zero-to-missing conversion happens before the train/test split, but statistical imputation is fitted only inside each training fold/model pipeline. This avoids using holdout observations to calculate imputation values.

## Representativeness and intended use

The Pima Indians Diabetes dataset is small and population-specific. It is not representative of Kenya's population or of all people who may be screened for diabetes. It should be used for educational experimentation and reproducible model-development exercises only.

The repository should retain the dataset's original source citation, redistribution terms and license information when those are verified. Do not infer that the dataset is unrestricted merely because it is publicly available.

## Privacy

The checked-in research CSV does not appear to contain direct patient identifiers. Do not add identifiable, confidential or real patient records to this repository. A production dataset requires separate lawful-basis, consent/notice, minimisation, retention, access-control and security review.
