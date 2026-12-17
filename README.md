# Multilingual Post-Purchase Resolution Assistant

A portfolio project exploring how a customer-support assistant can recommend the right next step after a purchase. The assistant is designed to handle English and French queries, retrieve relevant policies, and recommend troubleshooting, repair, a protection claim, or a return. It should ask for missing information, explain when a request is ineligible, or escalate when appropriate.

The project adapts an intelligent multimodal assistant assignment I designed for master's students at ISEP. The first version focuses on policy retrieval for one fictional product family: desktop speakers. A later version will use optional photos as evidence of visible damage, not as proof of policy eligibility.

**Status:** Day 1 focuses on the local retrieval baseline. Image classification, conversational routing, and SageMaker deployment are planned, not completed.

## Research question

**Does explicit resolution routing improve accuracy over plain retrieval-augmented generation (RAG) without increasing unsupported claims?**

The comparison will use the same language model, policy corpus, retriever, and held-out cases for both systems. The difference is whether the system explicitly selects a resolution route before generating its answer.

## Day 1: Policy retrieval

- **Corpus:** Fictional support policies for France (`FR`) and the United Kingdom (`UK`), available in English (`en`) and French (`fr`). Translations share a policy ID within each marketplace.
- **Retrieval:** A BM25 baseline filters by marketplace and language before ranking policies. The purchase marketplace is explicit: a query written in French does not necessarily concern a purchase in France.
- **Benchmark:** The target is 12 scenarios, each written in English and French. Each row records the expected resolution and supporting policy. These are separate labels: the assistant may find the correct policy but still need to ask when the customer bought the product.
- **Metrics:** Hit@1 is the fraction of cases with the expected policy ranked first. Hit@3 is the fraction with that policy anywhere in the top three. Results are reported separately for English and French. These metrics measure retrieval, not routing or answer quality.

## Run locally

Day 1 uses the Python standard library. No AWS credentials, API keys, or third-party packages are required. Run these commands from the repository root after adding the policies and scripts:

```bash
python3 -m src.retrieve --market FR --lang fr "justificatif pour une réparation"
python3 -m src.retrieve --market UK --lang en "return in original packaging"
python3 -m src.evaluate_retrieval
```

The first two commands show ranked policies for individual queries. The last reports Hit@1 and Hit@3 and prints cases where the top-ranked policy differs from the expected one.

## Repository layout

```text
data/policies.jsonl          Fictional policy corpus
eval/cases.csv               Bilingual benchmark and expected labels
src/retrieve.py              Marketplace-filtered BM25 retrieval
src/evaluate_retrieval.py    Retrieval evaluation by language
```

## Next steps

1. Compare a traditional image classifier with a pretrained vision model on the same held-out images.
2. Connect retrieval, optional image evidence, and resolution routing in a local Gradio demo.
3. Compare plain RAG with routed RAG. Report route accuracy, citation correctness, and how closely a local LLM judge agrees with manual labels.
4. Test one lightweight classifier on Amazon SageMaker AI, document the invocation and cleanup, and keep the GitHub demo runnable locally.

## Scope

This is an independent educational portfolio project. It is not affiliated with Amazon. Its policies are fictional and do not represent any retailer's policies or consumer law.
