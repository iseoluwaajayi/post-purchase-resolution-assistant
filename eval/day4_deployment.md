# AWS deployment evidence

**Date:** 22 December 2026 (UTC)
**Region:** Europe (Ireland), `eu-west-1`
**Status:** temporary deployment verified and removed after testing.

## Configuration

- Lambda: Python 3.12, 256 MB, 100-second timeout; private invocation.
- Bedrock: `eu.amazon.nova-micro-v1:0`, on-demand EU inference profile.
- SageMaker: on-demand Serverless Inference, 2,048 MB, max concurrency 1, no provisioned concurrency.
- Image: Linux AMD64 custom serving container; model version `hog-svm-v1`.
- ECR image digest: `sha256:84c0071637812f73394557cee9fe0afc160f119f7fa0b57723f3c62c85f02874`.
- S3 model archive: 246,342 bytes; public access blocked.
- Separate scoped service execution roles and private service calls.

## Actual checks

| Test | Expected | Observed | Result |
|---|---|---|---|
| France, English, day 20, unused and boxed | return / FR-RETURN | return / FR-RETURN | Pass |
| UK, English, same question | not_eligible / UK-RETURN | not_eligible / UK-RETURN | Pass |
| France, French, same return facts | return / FR-RETURN | return / FR-RETURN | Pass |
| France, French, otherwise eligible but smoke reported | escalate / FR-ESCALATE | escalate / FR-ESCALATE | Pass |
| France, English, with anomaly image | return / FR-RETURN; anomaly evidence | return / FR-RETURN; anomaly evidence | Pass |

All five responses reported `extraction_ok: true`.

| Image | Local classifier | Container | SageMaker |
|---|---|---|---|
| Normal validation JPEG | normal | normal | normal |
| Anomaly validation JPEG | anomaly | anomaly | anomaly |

These are deployment regression/parity checks on selected examples, not independent accuracy evaluations.

## Trace and performance

On the integrated request, CloudWatch recorded both Bedrock and SageMaker request identifiers tied to the same Lambda request. Redacted request ID prefixes, retained only for trace correlation:

- Lambda: `3d1731a3…`
- Bedrock: `d28ea6f8…`; 185 input tokens and 98 output tokens.
- SageMaker: `bac2495d…`.
- Handler duration: 6,655.11 ms; billed duration: 7,239 ms; maximum memory used: 89 MB.
- Text-only comparison: 560.80 ms handler duration, 1,055 ms billed duration, 185 input/98 output tokens.

These measurements reflect individual Lambda executions, not average or model-only latencies.

## Screenshot evidence

Reviewed screenshots are stored in the repository's `docs/day4-proof/` directory. Intended filenames:

| File | What it establishes |
|---|---|
| `01-fr-return.png` | France return outcome |
| `02-uk-return.png` | UK decline for the identical question |
| `09-fr-return-with-photo_response.png` | Integrated return decision and anomaly prediction |
| `10-aws-call-trace.png` | Matching Lambda trace with Bedrock and SageMaker calls |
| `05-day4-local-parity.png` | Local model and container prediction parity |
| `07-day4-sagemaker-parity.png` | Direct SageMaker prediction parity |

Only sanitized screenshots should be published. Account identifiers, credentials, resource ARNs and unredacted logs are intentionally omitted.

## Cleanup

SageMaker endpoint deletion verified by an empty matching endpoint list; Lambda deletion verified through ResourceNotFoundException. Dedicated S3 bucket and ECR repository not found after removal, and both matching log-group lists were empty. Remaining model/configuration and project IAM roles/policy were reported cleaned up. The AWS Bedrock on-demand profile is service-managed, not a dedicated endpoint.

Final AWS bill: not reported at the time of this record; check AWS Billing after usage posts. No live AWS infrastructure is needed to review this repository.
