# Engineering roadmap

This roadmap separates implemented repository improvements from work that requires additional evidence or decisions.

## Completed in this engineering update

- [x] Add project overview and setup instructions.
- [x] Add a conventional Python package structure.
- [x] Validate dataset schema and target labels.
- [x] Put preprocessing inside scikit-learn pipelines.
- [x] Compare Logistic Regression and Random Forest using training-only cross-validation.
- [x] Add held-out evaluation metrics and run metadata.
- [x] Add optional FastAPI inference endpoint.
- [x] Add automated tests and GitHub Actions CI.
- [x] Document dataset, model limitations, architecture and privacy safeguards.

## Next priorities

### Research quality
- [ ] Verify and document original dataset provenance and redistribution terms.
- [ ] Re-run the training workflow in a clean environment and review generated metrics.
- [ ] Add calibration analysis and precision-recall curves.
- [ ] Evaluate threshold trade-offs with a pre-defined use case and cost framework.
- [ ] Seek external validation on a representative, appropriately governed dataset.
- [ ] Assess subgroup performance and uncertainty.

### Product and operations
- [ ] Define a specific user and workflow before designing a product.
- [ ] Add authentication, authorization, monitoring and rate limiting before any hosted API.
- [ ] Add model registry, artifact integrity checks and controlled release/versioning.
- [ ] Add deployment automation and operational runbooks after a hosting target is selected.
- [ ] Complete privacy, clinical safety and regulatory assessments before real-world use.

## Release gate

Do not describe this project as clinically validated, production-ready or suitable for patient decisions until the relevant independent validation, security, privacy, clinical and regulatory work has been completed.
