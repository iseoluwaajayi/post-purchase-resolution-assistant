# Multilingual Post-Purchase Resolution Assistant

**English and French customer support • Policy retrieval and ranking • Multimodal ML • AWS deployment**

An independent applied-science portfolio project exploring how a post-purchase support assistant can make evidence-based, marketplace-specific decisions. The system combines multilingual retrieval, classical machine learning, deep learning, language-model evaluation, and deterministic eligibility rules. A bilingual return-assistant backend was successfully deployed on AWS Lambda using Amazon Bedrock and a custom computer-vision model hosted on Amazon SageMaker AI.

**Status:** Local experiments and a temporary integrated AWS deployment completed. The AWS resources were removed after testing and collecting evidence. A local demo remains available without AWS.

> Educational demonstration only. The policies are fictional, limited to a desktop-speaker product, and do not represent Amazon policies, actual consumer rights, or live support. The project is not affiliated with Amazon. The photo classifier uses an industrial anomaly dataset as a proxy; it is not a validated speaker-damage or safety detector.

## 1. Problem and research question

Post-purchase requests can require troubleshooting, repair, a protection claim, a return, clarification, or escalation. A reliable assistant must identify the applicable marketplace and language, find relevant policies, distinguish known facts from missing information, and avoid inventing eligibility conditions.

**Research question:** Does explicit resolution routing improve accuracy over plain retrieval-augmented generation (RAG) without increasing unsupported claims?

The project compares a plain RAG baseline with a model-routed baseline and then explores a rule-backed design to address observed eligibility and grounding failures.

## 2. Highlights

- 20 bilingual synthetic policy records: five policy topics, two marketplaces, and two languages.
- BM25 versus multilingual dense retrieval with `intfloat/multilingual-e5-small`.
- HOG + SVM versus a frozen ImageNet-pretrained ResNet18 backbone with a trained classification head.
- Local Qwen2.5-based RAG, structured customer-fact extraction, and LLM-as-judge evaluation.
- Explicit FR/UK return rules, strict JSON fact validation, and smoke/overheating escalation.
- **Verified AWS deployment:** Bedrock for structured fact extraction, Lambda for orchestration and rule evaluation, and SageMaker Serverless Inference for image classification.
- One integrated request verified against CloudWatch request IDs for both AWS model services.

## 3. System architecture

### Local experimental pipeline

```mermaid
flowchart TD
    Q[Question + marketplace + language] --> R[BM25 or multilingual dense retrieval]
    R --> P[Plain RAG]
    R --> A[Explicitly routed RAG]
    P --> E[Offline route and citation evaluation]
    A --> E
    Q --> F[Local LLM fact extraction]
    F --> V[Validate structured facts]
    V --> D[Deterministic return and escalation rules]
    D --> O[Bilingual response]
    I[Optional validation photo] --> S[HOG + SVM / frozen ResNet18]
    S --> X[Separate experimental visual evidence]
    X --> O
```

The local experiments distinguish retrieval performance from downstream decision quality. The rule-backed return assistant is a later design iteration. It is not a claim that the earlier RAG experiment achieved high resolution accuracy.

### AWS deployment (Day 4)

```mermaid
flowchart LR
    G[Gradio on Mac] -->|Signed private invocation| L[AWS Lambda]
    L --> B[Amazon Bedrock: Nova Micro]
    B -->|Structured facts| L
    L --> D[Python validation and eligibility rules]
    D --> L
    L -->|Optional JPEG only| S[Amazon SageMaker Serverless Inference]
    S -->|Visual label| L
    E[Amazon ECR: Docker image] --> S
    M[Amazon S3: model.tar.gz] --> S
    L --> C[Amazon CloudWatch]
    S --> C
    L -->|Policy decision + optional photo evidence| G
```

Gradio is a private local interface, not a publicly hosted application. Lambda runs the backend on AWS. Bedrock uses a managed foundation model to extract facts, while the SageMaker endpoint serves the personally trained HOG + SVM pipeline. Both are invoked through the same interaction when a photo is supplied. The AWS return path uses fact extraction and deterministic rules rather than sending retrieved passages to Bedrock; it is **not** a managed Bedrock Knowledge Base or a deployed RAG experiment.

## 4. Data and marketplace policy design

### Text corpus

The synthetic corpus (`data/policies.jsonl`) contains policy IDs, marketplace codes, language codes, and policy text. Retrieval filters by both marketplace and language before ranking.

| Policy | Fictional rule |
|---|---|
| France return | Up to 30 days, unused, original packaging |
| UK return | Up to 14 days, unused, original packaging |
| Repair | Confirmed fault within 180 days, with proof of purchase |
| Protection | Accidental damage with an active protection plan at the incident |
| Troubleshooting | No sound and no reported visible damage, smoke, or overheating; basic checks |
| Escalation | A report of smoke or overheating overrides the normal resolution path |

French-language questions can apply to the UK marketplace and English questions can apply to France. Language is never used as a substitute for marketplace selection.

The original labelled test benchmark contains 24 inputs: 12 underlying scenarios, each represented in English and French. The corpus and benchmark are intentionally small and synthetic.

### Visual dataset

The image branch uses the **PCB2** category of the [VisA (Visual Anomaly) dataset](https://github.com/amazon-science/spot-diff), associated with *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation* (ECCV 2022). The dataset is distributed under CC BY 4.0. Use the published two-class high-shot split; reserve part of the training data for validation and preserve the official test partition.

The labels are `normal` and `anomaly`. This is a technical proxy experiment using PCB images, not labelled customer photos. The full dataset and model binaries are intentionally not distributed in this repository.

## 5. Experimental methods

### Day 1: Lexical retrieval

Implement BM25-style scoring in Python, using Unicode normalization, case folding, tokenization, inverse document frequency and document-length normalization. Rank only documents from the selected marketplace and language.

**Metrics:** Hit@1 is the proportion of questions where the correct policy ranks first; Hit@3 is the proportion where it is among the first three results.

### Day 2: Visual classification

**HOG + SVM**

- Grayscale conversion; resize to 128 × 128.
- Nine orientations, 8 × 8 pixels per cell, 2 × 2 cells per block, L2-Hys normalization.
- StandardScaler and LinearSVC, with hyperparameters selected on validation data rather than the test set.

**Frozen ResNet18**

- ImageNet-pretrained backbone, frozen feature extractor and a two-class linear head.
- Evaluate both approaches on the same held-out test partition.
- Report accuracy, macro-F1, anomaly recall and confusion matrices; anomaly recall is important when false negatives matter.

The numerical held-out comparison is reported in Section 6 and in [`eval/day2_vision.txt`](eval/day2_vision.txt). Reproduce it with `python -m src.evaluate_vision`. Deployment parity below is a separate check, not held-out accuracy.

### Day 3: Multilingual dense retrieval, RAG and evaluation

Use `intfloat/multilingual-e5-small` embeddings, with query/passage prefixes and normalized similarity scores. Compare lexical and dense retrieval; then compare plain and explicitly routed RAG using Qwen2.5-1.5B-Instruct as the local generator.

The evaluation separates:

- **Route accuracy:** whether the selected resolution matches the labelled route.
- **Citation accuracy:** whether the selected policy matches the expected policy and was retrieved.
- **Generation latency:** elapsed generation seconds.
- **Correctness and grounding:** rubric-based review comparing reference labels with Qwen2.5-3B-Instruct as an LLM judge. The reference label columns are named `human_correct` and `human_grounded`; because independent human review of the AI-assisted labels has not been established, the reported results are reference–judge agreement, not claimed independent human–judge calibration.

### V2: Rule-backed return assistant

The local V2 and cloud return assistant separate fact extraction from decision-making:

1. Extract purchase age, unused status, original packaging, smoke, and overheating.
2. Validate field types and supporting evidence. Unknown is represented by `null`, not `false`.
3. Apply the deterministic marketplace rules in `src/eligibility.py`.
4. Render a bilingual response aligned with the decision. Missing required facts lead to clarification; an affirmative smoke or overheating report takes precedence.
5. Present optional photo evidence separately. A photo is not a condition of eligibility.

This design addresses two observed failures in the original LLM baseline: inventing a requirement to supply a photo and misapplying the UK return window. The subsequent AWS examples are targeted regression checks, not independent evidence of generalization to all support intents.

## 6. Recorded results

### Retrieval

| Method | Language | Hit@1 | Hit@3 |
|---|---|---:|---:|
| BM25 | EN | 11/12 (91.7%) | 11/12 (91.7%) |
| BM25 | FR | 9/12 (75.0%) | 12/12 (100%) |
| Multilingual E5-small | EN | 11/12 (91.7%) | 12/12 (100%) |
| Multilingual E5-small | FR | 11/12 (91.7%) | 12/12 (100%) |

BM25 ranked the gold policy first in 20/24 cases (83.3%) and among the first three in 23/24 (95.8%). Dense retrieval improved the corresponding scores to 22/24 (91.7%) and 24/24 (100%). The largest gain was French Hit@1, from 75.0% to 91.7%. Notably, BM25 missed the expected UK escalation policy entirely in the top three for English case C11. Dense retrieval recovered it according to the benchmark totals. Strong retrieval does not imply that the downstream generator uses the evidence correctly.

Source: [`eval/day1_bm25.txt`](eval/day1_bm25.txt) and the multilingual dense-retrieval evaluation.

### Visual classification (same held-out VisA PCB2 split)

| Model | Accuracy | Macro-F1 | Anomaly recall |
|---|---:|---:|---:|
| HOG + SVM | 79.09% | 0.6520 | **87.50%** |
| Frozen ResNet18 + Linear | **91.59%** | **0.7733** | 67.50% |

Confusion matrices (rows: true normal/anomaly; columns: predicted normal/anomaly):

| Model | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| HOG + SVM | 313 | 87 | 5 | 35 |
| Frozen ResNet18 + Linear | 376 | 24 | 13 | 27 |

The test set contains 400 normal and 40 anomaly images (440 total). ResNet18 achieved higher overall accuracy and macro-F1, but HOG + SVM detected 35/40 anomalies compared with 27/40 for ResNet18. HOG + SVM also produced more false positives (87 versus 24). The deployment used the existing compact HOG + SVM pipeline and illustrates the trade-off between anomaly recall and false-positive rate. It does not establish that the SVM is the best model for real product damage or safety decisions.

Source: [`eval/day2_vision.txt`](eval/day2_vision.txt).

### RAG (original held-out benchmark)

| Method | Language | Route accuracy | Citation accuracy | Mean generation time |
|---|---|---:|---:|---:|
| Plain | EN | 41.7% (5/12) | 33.3% (4/12) | 2.38 s |
| Plain | FR | 25.0% (3/12) | 8.3% (1/12) | 2.96 s |
| Routed | EN | 33.3% (4/12) | 16.7% (2/12) | 3.77 s |
| Routed | FR | 25.0% (3/12) | 16.7% (2/12) | 4.38 s |

**Aggregate:** plain RAG achieved 8/24 route decisions (33.3%), 5/24 citations (20.8%), and mean generation latency of 2.67 s. Routed RAG achieved 7/24 (29.2%), 4/24 (16.7%), and 4.08 s. The additional route-selection step did not improve this baseline and added latency. With only 24 cases (and paired translations), the difference is too small to conclude one method is generally superior. Because retrieval recall was already high, decision and answer grounding were the main areas selected for improvement.

### LLM-as-judge agreement

The test evaluation covered 48 outputs (24 cases × 2 RAG methods). All 48 paired ratings were valid for each rubric.

| Dimension | Agreements | Disagreements | Agreement |
|---|---:|---:|---:|
| Correctness | 42/48 | 6 | 87.5% |
| Groundedness | 40/48 | 8 | 83.3% |

Correctness disagreements included C05 and C11, where the judge accepted outputs rejected by the reference labels in smoke/escalation scenarios. For groundedness, the judge rejected seven outputs accepted by the reference labels and accepted one that the reference labels rejected. Raw agreement is not model accuracy or independent human validation, and agreement alone is insufficient to justify production decisions. An independently annotated calibration set is a next step.

Source: [`eval/day3_judge.txt`](eval/day3_judge.txt).

### AWS deployment regression tests (22 December 2026)

| Test | Expected decision | Observed decision | Result |
|---|---|---|---|
| FR, EN, day 20, unused and boxed | Return / FR-RETURN | Return / FR-RETURN | Pass |
| UK, EN, identical question | Not eligible / UK-RETURN | Not eligible / UK-RETURN | Pass |
| FR, FR, same return facts | Return / FR-RETURN | Return / FR-RETURN | Pass |
| FR, FR, day 20 with reported smoke | Escalate / FR-ESCALATE | Escalate / FR-ESCALATE | Pass |
| FR, EN, same return facts plus anomaly photo | Return / FR-RETURN; separate anomaly evidence | Return / FR-RETURN; anomaly | Pass |

All five responses reported successful structured extraction. The first four are text-only regression probes. The fifth is the integrated multimodal smoke test, not a fifth independent benchmark case.

| VisA validation image | Original model | Docker container | SageMaker |
|---|---|---|---|
| Normal | normal | normal | normal |
| Anomaly | anomaly | anomaly | anomaly |

Both image predictions matched across the three execution environments. The comparison used the same prepared JPEGs. This establishes serving parity for two samples, not a metric of model generalization.

**Example cloud interaction:** a 20-day, unused, originally boxed France speaker return with an anomaly photo produced:

```json
{
  "route": "return",
  "policy_id": "FR-RETURN",
  "answer": "The speaker qualifies for a return under this demo policy.",
  "extraction_ok": true,
  "photo_evidence": {
    "label": "anomaly",
    "model_version": "hog-svm-v1"
  }
}
```

The same request was verified in CloudWatch using the matching Lambda trace ID and individual request IDs for both Bedrock and SageMaker (sanitized in the public evidence).

| Example Lambda invocation | Input / output tokens | Handler duration | Billed duration |
|---|---:|---:|---:|
| Text-only France | 185 / 98 | 560.80 ms | 1,055 ms |
| Integrated France + photo | 185 / 98 | 6,655.11 ms | 7,239 ms |

These are single observed Lambda invocations, including orchestration/model calls, not average latency or pure model execution time. No production traffic or load test was conducted.

## 7. Deployment design and evidence

| Component | Purpose |
|---|---|
| AWS Lambda | Python 3.12, 256 MB; private signed invocation, fact validation and decision logic |
| Amazon Bedrock | Nova Micro via EU inference profile `eu.amazon.nova-micro-v1:0`; managed on-demand LLM inference |
| SageMaker AI | On-demand Serverless Inference, 2,048 MB, concurrency 1; custom scikit-learn inference container |
| ECR | Private Linux AMD64 serving image, referenced by digest |
| S3 | Private model archive (246,342 bytes) with public access blocked |
| IAM | Separate service roles; narrowly scoped resource permissions and role passing |
| CloudWatch | Scoped logs, per-request trace, token counts, and Lambda execution metrics |

The deployment was tested in Europe (Ireland), `eu-west-1`. The Bedrock EU inference profile may route within supported EU regions. The SageMaker endpoint had no provisioned concurrency. On-demand inference and short tests avoid an always-on server; associated storage, data processing, and logs can still incur charges. The endpoint, Lambda function, model/configuration, dedicated S3 bucket, ECR repository, log groups, and temporary IAM roles were removed after the demo. No live endpoint is required to review the repository.

### Screenshots and reproducible evidence

**All deployment screenshots are located in [`docs/day4-proof`](docs/day4-proof/).** The additional [deployment report](eval/day4_deployment.md) summarizes the recorded predictions, timings, trace and cleanup.

| Screenshot | What it demonstrates |
|---|---|
| [France return](docs/day4-proof/01-fr-return.png) | Correct return under the fictional FR policy |
| [UK non-eligibility](docs/day4-proof/02-uk-return.png) | Different result for the identical question under the UK policy |
| [Integrated France return and photo](docs/day4-proof/09-fr-return-with-photo_response.png) | Valid return plus separate SageMaker anomaly evidence |
| [CloudWatch trace](docs/day4-proof/10-aws-call-trace.png) | Matched request showing both Bedrock and SageMaker calls |
| [Local parity](docs/day4-proof/05-day4-local-parity.png) | Original trained model and Docker predictions |
| [SageMaker parity](docs/day4-proof/07-day4-sagemaker-parity.png) | Cloud predictions on the same JPEGs |

## 8. Repository guide

```text
data/
  policies.jsonl                 Synthetic bilingual policy corpus
eval/
  cases.csv                      Original labelled text benchmark
  dev_cases.csv                  Development examples
  day1_bm25.txt                  BM25 results
  day2_vision.txt                Vision metrics and confusion matrices
  day3_judge.txt                 Agreement and disagreement results
  day4_deployment.md             Verified AWS deployment record
src/
  retrieve.py                    BM25 retrieval
  evaluate_retrieval.py          Retrieval metrics
  prepare_vision.py              Prepare the visual data split
  train_svm.py                   HOG + SVM training
  train_resnet.py                Frozen-backbone training
  evaluate_vision.py             Held-out visual comparison
  vision_demo.py                 Local multimodal demonstration
  evaluate_rag.py                RAG evaluation
  judge.py                       Judge evaluation
  eligibility.py                 Deterministic return eligibility
  test_eligibility.py            Unit tests
  extract_return_facts.py        Structured fact extraction
  app_return_text_v2.py          Local rule-backed text demo
  app_aws_day4.py                 Local Gradio client for AWS
deploy/
  day4_lambda/handler.py          Lambda backend
  day4/
    preprocess.py                 Exact Day 2 HOG preprocessing
    app.py                        SageMaker inference server
    Dockerfile
    requirements.txt
docs/day4-proof/                  Sanitized deployment screenshots
```

Generated local files, cloud configuration, credentials, full visual data and trained binaries are excluded from Git. The repository contains code and small evaluation artifacts, not the original VisA archive or AWS credentials.

## 9. Reproduce locally (without an AWS account)

Run from the repository root. Python 3.12 is the deployment runtime; use the recorded project requirements if available. Install the local dependencies in an isolated virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy pillow scikit-image scikit-learn joblib \
  torch torchvision transformers sentence-transformers gradio
```

Model weights used in the local language-model experiments are downloaded on first use and can require several gigabytes of disk space. Running locally does not require Bedrock or SageMaker.

```bash
python -m src.evaluate_retrieval
python -m unittest src.test_eligibility -v
python -m src.app_return_text_v2
```

For vision, download VisA from its [official data-preparation page](https://github.com/amazon-science/spot-diff#data-preparation) (the original archive is approximately 1.93 GB). Prepare PCB2 and the manifest beneath `data/visa/`, preserving the published test split. Then:

```bash
python -m src.prepare_vision
python -m src.train_svm
python -m src.train_resnet
python -m src.evaluate_vision
python -m src.vision_demo
```

Reproduce the original RAG and judge experiments separately:

```bash
python -m src.evaluate_rag --split test
python -m src.judge --split dev
```

Use the reviewed label CSVs when evaluating judge agreement. Keep prompts and evaluation criteria fixed before scoring test data.

## 10. Reproduce the temporary cloud deployment

This is optional for reviewers; a cloud account and potentially billable AWS usage are required. The repository records the implementation, not a live service.

1. Use a non-root AWS CLI identity and temporary credentials. Set the region to `eu-west-1`; check relevant quotas, model/profile availability and costs.
2. Create distinct scoped Lambda and SageMaker execution roles restricted to the selected Bedrock profile/destination models, private ECR image, S3 artifact, logs and single SageMaker endpoint. Allow the deployer to pass only those roles to their designated services. Do not commit any account-specific policy JSON.
3. Package and test the Lambda handler, retaining the existing eligibility logic:

   ```bash
   mkdir -p .day4-work
   zip -j .day4-work/lambda.zip deploy/day4_lambda/handler.py src/eligibility.py
   ```

4. Package the fitted HOG + SVM pipeline and build the Linux AMD64 serving image. This requires the Day 2 training artifact and the same model-library versions recorded during training:

   ```bash
   cp models/hog_svm.joblib .day4-work/model.joblib
   tar -czf .day4-work/model.tar.gz -C .day4-work model.joblib
   PYVER=$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
   docker buildx build --platform linux/amd64 --load --provenance=false \
     --build-arg "PYTHON_VERSION=$PYVER" -t ppra-hog:day4 deploy/day4
   ```

5. Check local Docker predictions on the same validation images before uploading. Upload only the archive to a private S3 bucket and the serving image to a private ECR repository.
6. Deploy Lambda first and verify a text-only request. Configure `BEDROCK_PROFILE=eu.amazon.nova-micro-v1:0`. Then create a SageMaker model, endpoint configuration and on-demand Serverless Inference endpoint using the 2,048 MB / max concurrency 1 configuration. Check `InService`. Compare its predictions with the local model.
7. Update Lambda's environment to retain `BEDROCK_PROFILE` and add `PHOTO_ENDPOINT` with the actual endpoint name. Run the authenticated local Gradio client:

   ```bash
   export PPRA_LAMBDA_FUNCTION="<your Lambda function name>"
   python -m src.app_aws_day4
   ```

8. Test the same question with and without a validation JPEG. Record the route, policy ID, photo label and matching trace metadata. Clean up all temporary resources after verification; inspect Billing once usage posts. See the [SageMaker Serverless guide](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html), [custom container documentation](https://docs.aws.amazon.com/sagemaker/latest/dg/adapt-inference-container.html) and [Bedrock Converse documentation](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html).

## 11. Limitations and future work

- Policies and customer questions are synthetic, English/French only, and restricted to two marketplaces and a small set of resolution intents.
- The visual dataset is not a customer-photo dataset. Do not infer actual damage or warranty eligibility from a PCB anomaly prediction.
- A small corpus and high Hit@3 do not establish end-to-end accuracy. The original RAG results expose a substantial downstream decision-quality problem.
- The later rule-backed path focuses on return and escalation rather than demonstrating all five intents in the cloud. Exact evidence matching and strict types help, but do not guarantee semantic extraction correctness or real-world safety.
- Judge and generator share a model family; independent human calibration and a larger, newly held-out multilingual benchmark are needed.
- The cloud demonstration uses a handful of requests, not a production load test or real customer traffic.

**Proposed online A/B experiment (not conducted):** randomly assign eligible conversations to plain RAG or a rule-backed alternative; predefine verified successful resolution rate as the primary outcome, with incorrect routing and missed escalation as guardrails. Use a prospective sample-size calculation, stratify by marketplace and language, monitor latency, and define rollback criteria before an experiment. No customers were enrolled in this project.

## 12. Acknowledgements

Developed as an independent educational portfolio project by **Idowu Ajayi**, building on a master's-level intelligent-assistant assignment. VisA data is credited to its authors and distributed separately under its own license; see the [official dataset repository](https://github.com/amazon-science/spot-diff). Foundation models, pretrained weights and third-party libraries are subject to their own terms.
