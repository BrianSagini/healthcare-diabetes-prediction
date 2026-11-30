# Architecture

## Current research workflow

```text
CSV dataset
   |
   v
Schema and target validation
   |
   v
Feature preparation (documented invalid zero measurements -> missing)
   |
   v
Stratified train / holdout split
   |
   +--> Training partition: stratified cross-validation and model selection
   |          |
   |          v
   |      Imputation / scaling / estimator fitted inside each fold
   |          |
   |          v
   |      Selected fitted pipeline
   |
   +--> Holdout partition: one final evaluation
              |
              v
        Metrics and evaluation JSON
```

## Runtime API

The optional FastAPI service loads the saved scikit-learn pipeline and accepts validated feature values. It returns a probability-like model score and a threshold-based research label.

The API is intentionally a thin inference layer. It does not store patient records, provide treatment advice, authenticate users, or implement a clinical workflow. Those capabilities would require a separate security, privacy, clinical and regulatory design before any real deployment.

## Engineering decisions

- Keep preprocessing inside the estimator pipeline to avoid fitting imputers or scalers on held-out data.
- Keep the final holdout separate from model selection.
- Save the full preprocessing-plus-model pipeline, not only the estimator.
- Record the dataset SHA-256 digest and training configuration with each evaluation run.
- Keep generated model files and reports out of version control.
