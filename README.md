# Diabetes Risk Prediction & Healthcare Analytics

<p align="center">
  <img src="notebooks/healthcare_diabetes_banner.png" alt="Healthcare analytics and diabetes risk prediction" width="100%" />
</p>

<p align="center">
  <strong>An end-to-end, reproducible machine-learning research project for diabetes risk classification.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/ML-scikit--learn-orange?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Status-Research%20prototype-yellow" alt="Research prototype" />
  <img src="https://img.shields.io/badge/Clinical%20use-Not%20validated-red" alt="Not clinically validated" />
</p>

## Overview

This project explores the use of structured clinical and demographic variables to classify diabetes outcomes in the Pima Indians Diabetes dataset. It combines exploratory data analysis with a reproducible training pipeline, model evaluation, and an optional prediction API.

The repository is a **research and portfolio project**. Its predictions are not a diagnosis, clinical recommendation, or substitute for assessment by a qualified healthcare professional.

## Project highlights

- Dataset validation and explicit handling of physiologically implausible zero measurements.
- Train/test separation before model fitting.
- Imputation and scaling fitted inside scikit-learn pipelines to reduce data leakage.
- Stratified holdout evaluation and cross-validation on training data.
- Comparison of Logistic Regression and Random Forest baselines.
- ROC-AUC, average precision, precision, recall, F1, specificity and confusion-matrix reporting.
- Persisted model pipeline, metadata and evaluation report.
- FastAPI inference endpoint with input validation.
- Automated tests and continuous integration, including a full training run against the committed dataset.

## Repository structure

```text
.
├── .github/workflows/ci.yml
├── data/
│   └── raw/diabetes.csv
├── docs/
│   ├── architecture.md
│   ├── data-card.md
│   ├── model-card.md
│   ├── privacy-and-safety.md
│   └── roadmap.md
├── models/                 # Generated locally; not committed
├── notebooks/
│   ├── Diabetes Prediction Using Machine Learning.ipynb
│   └── healthcare_diabetis_project.ipynb
├── reports/                # Generated locally; not committed
├── src/diabetes_risk/
│   ├── api.py
│   ├── data.py
│   └── train.py
├── tests/
├── .gitignore
├── pyproject.toml
└── requirements.txt
```

## Quick start

### 1. Requirements

- Python 3.10 or newer
- pip
- Git

### 2. Clone and install

```bash
git clone https://github.com/BrianSagini/healthcare-diabetes-prediction.git
cd healthcare-diabetes-prediction

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 3. Run tests and lint

```bash
pytest
ruff check src tests
```

### 4. Train and evaluate

```bash
python -m diabetes_risk.train --data data/raw/diabetes.csv
```

The command writes the selected fitted pipeline to `models/` and evaluation artefacts to `reports/`. These generated files are intentionally excluded from Git. GitHub Actions also runs this training command and stores the model and evaluation report as downloadable workflow artefacts. See [the model card](docs/model-card.md) for the evaluation design and limitations.

### 5. Start the prediction API

Train the model first, then run:

```bash
uvicorn diabetes_risk.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Open the interactive API documentation at `http://127.0.0.1:8000/docs`.

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Pregnancies": 2,
    "Glucose": 120,
    "BloodPressure": 70,
    "SkinThickness": 25,
    "Insulin": 80,
    "BMI": 28.5,
    "DiabetesPedigreeFunction": 0.4,
    "Age": 30
  }'
```

The API returns a model score and a threshold-based research classification. It does not provide a medical diagnosis.

## Dataset

The repository contains 768 observations and eight input variables, plus the binary `Outcome` target. The feature names are:

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skin-fold thickness |
| Insulin | 2-hour serum insulin |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |
| Outcome | Dataset target (0 or 1) |

Some zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing during preprocessing. Zero is retained for Pregnancies and is not globally replaced. The dataset is small and population-specific; see [the data card](docs/data-card.md).

## Findings at a glance

The following figures summarise the reproducible training run executed by GitHub Actions on 30 November 2026. The model was selected using cross-validation on the training partition; the holdout set was used only for final evaluation.

### Candidate model comparison

![Five-fold cross-validation ROC-AUC comparison](docs/images/model-comparison.svg)

Logistic Regression was selected with mean cross-validation ROC-AUC of **0.8444**, compared with **0.8389** for Random Forest.

### Held-out model performance

![Holdout model performance metrics](docs/images/holdout-performance.svg)

On the seeded 20% holdout set, Logistic Regression achieved **81.26% ROC-AUC**, **73.38% accuracy**, **70.37% recall**, **60.32% precision**, and **75.00% specificity** at the default 0.50 threshold.

### What the model got right and wrong

![Holdout confusion matrix](docs/images/holdout-confusion-matrix.svg)

The confusion matrix contains 75 true negatives, 25 false positives, 16 false negatives and 38 true positives across 154 held-out observations.

These figures are descriptive results from one random split of a small source dataset. They are not external validation, calibrated clinical probabilities or evidence of clinical utility. See the [model card](docs/model-card.md) for methodology and limitations.

## Evaluation approach

The training workflow:

1. Validates required columns, target values and basic data types.
2. Creates a stratified 80/20 holdout set using a fixed random seed.
3. Fits imputation and scaling only within the training folds using scikit-learn pipelines.
4. Compares Logistic Regression and Random Forest using five-fold stratified cross-validation on the training partition.
5. Selects the model by mean cross-validated ROC-AUC.
6. Evaluates the selected model once on the held-out test partition.
7. Saves the fitted pipeline, metrics, classification report and dataset/run metadata.

The checked-in diagrams document the successful CI run. Run the training command locally to generate fresh metrics for the current dataset file; update the diagrams and model card whenever the dataset or methodology changes.

## Interactive notebooks

The notebooks are maintained companions to the Python package:

1. [Exploratory Data Analysis & Reproducible Modelling](notebooks/healthcare_diabetis_project.ipynb) — dataset overview, zero-sentinel review, feature distributions, model training and evaluation.
2. [Model Evaluation & Findings](notebooks/Diabetes%20Prediction%20Using%20Machine%20Learning.ipynb) — cross-validation comparison, holdout metrics and confusion-matrix interpretation.

Run the training command before opening the second notebook. Both notebooks load the same training implementation and evaluation JSON used by the command-line workflow; they do not maintain separate model-training logic.

## Documentation

- [Architecture](docs/architecture.md)
- [Data card](docs/data-card.md)
- [Model card](docs/model-card.md)
- [Privacy and safety](docs/privacy-and-safety.md)
- [Roadmap](docs/roadmap.md)

## Limitations and responsible use

- The dataset contains only 768 records and is not representative of all populations.
- The target represents the label in the source dataset; it is not a prospective diagnosis of future diabetes.
- The notebooks are maintained analysis companions to the Python training package; run them from top to bottom to regenerate exploratory plots and evaluation figures.
- The project has not undergone external clinical validation, prospective evaluation, regulatory assessment or security certification.
- Do not use this project to make decisions about an individual's diagnosis, treatment, insurance, employment or access to services.

## Contributing

Issues and pull requests are welcome. Please read the roadmap and document changes to data assumptions, evaluation methodology and model behaviour. Never submit identifiable patient information, credentials, model secrets or private datasets.

## License

No open-source license is currently declared. Unless a license is added, the repository's contents remain subject to applicable copyright law; public visibility does not automatically grant permission to reuse them.

---

**Author:** Brian Sagini  
**Repository:** [BrianSagini/healthcare-diabetes-prediction](https://github.com/BrianSagini/healthcare-diabetes-prediction)
