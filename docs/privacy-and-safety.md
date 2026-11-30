# Privacy, security and safety

## Current scope

This repository is a public research project using a small, non-identifying example dataset. The API is a local demonstration and is not a hardened production service.

## Before handling real health data

A deployment team must complete, at minimum:

1. Document the purpose, lawful basis and data flows for every category of personal and health data.
2. Assess whether a data protection impact assessment is required and complete it where appropriate.
3. Minimise collected fields and define retention/deletion periods.
4. Encrypt data in transit and at rest; manage keys and secrets outside source control.
5. Enforce authentication, role-based authorization and least privilege.
6. Record access and administrative actions without logging sensitive payloads.
7. Validate input, rate-limit endpoints and protect model files and infrastructure.
8. Establish backup, incident response, vulnerability management and recovery procedures.
9. Assess third-party processors, hosting locations and cross-border data transfers.
10. Obtain appropriate clinical, legal, security and regulatory review before any deployment.

## Repository safeguards

- Never commit credentials, tokens, private keys, patient exports or production model files.
- Use environment variables or a managed secrets service for deployment configuration.
- Keep dependencies patched and review automated security alerts.
- Do not expose the demonstration API directly to the public internet without a separate security design.
- Treat model artifacts as executable trusted files; only load artifacts from controlled, verified sources.

## Kenyan context

Any Kenyan deployment should be reviewed against the Data Protection Act, 2019, applicable regulations and relevant health-sector requirements. This document is an engineering checklist, not legal advice or a compliance certification.

## Safety statement

The model is not a diagnostic device and must not be used to diagnose, treat, or rule out diabetes. Its score is not a clinically calibrated probability.
