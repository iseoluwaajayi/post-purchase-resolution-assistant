import json

from src.local_llm import LocalLLM, parse_json
from src.retrieve_dense import DenseRetriever

ROUTES = [
    "troubleshoot", "repair", "protection_claim",
    "return", "clarify", "escalate", "not_eligible"
]

SYSTEM = f"""
You are an assistant for a fictional online retailer.
Use only the supplied customer facts and retrieved policies.
Do not invent eligibility conditions or missing facts.
Choose one route from: {", ".join(ROUTES)}.
If eligibility facts are missing, ask for them (clarify).
If known facts fail the applicable rule, use not_eligible.
Confirmed smoke or overheating takes priority: escalate.
A denial of smoke or overheating is not a safety incident.
Answer in the requested language.
Cite only a retrieved policy ID. Use an empty policy_id
if none supports the decision.
Optional image evidence is experimental and cannot prove
eligibility, product functionality, or safety.
Return JSON only.
"""

class RAGEngine:
    def __init__(self):
        self.retriever = DenseRetriever()
        self.llm = LocalLLM("Qwen/Qwen2.5-1.5B-Instruct")

    def answer(self, question, market, lang, method,
               photo_evidence=None, hits=None):

        if hits is None:
            hits = self.retriever.retrieve(
                question, market, lang
            )

        context = "\n".join(
            f'[{doc["policy_id"]}] {doc["text"]}'
            for doc, score in hits
        )

        prompt = (
            f"Marketplace: {market}\n"
            f"Language: {lang}\n"
            f"Question: {question}\n"
            f"Retrieved policies:\n{context}\n"
            f"Visual evidence: {photo_evidence}\n"
        )

        selected_route = None
        routing_raw = None

        if method == "routed":
            routing_raw = self.llm.generate(
                SYSTEM,
                prompt + '\nSelect the route. Output {"route":"..."}',
                max_new_tokens=40
            )

            selected_route = parse_json(routing_raw).get("route")

            if selected_route not in ROUTES:
                return {
                    "route": "invalid",
                    "policy_id": "",
                    "answer": "",
                    "selected_route": "invalid",
                    "retrieved_ids": [
                        doc["policy_id"] for doc, _ in hits
                    ],
                    "context": context,
                    "raw": routing_raw
                }

        if method == "routed":
            instruction = (
                f"Use the selected route: {selected_route}. "
                "Explain the decision using the supplied policies."
            )
        elif method == "plain":
            instruction = "Choose a route and explain your decision."
        else:
            raise ValueError("Unknown RAG method")

        raw = self.llm.generate(
            SYSTEM,
            prompt + "\n" + instruction +
            '\nOutput {"route":"...", "policy_id":"...", "answer":"..."}'
        )

        result = parse_json(raw)

        route = result.get("route", "invalid")
        if route not in ROUTES:
            route = "invalid"

        # Flag inconsistency rather than silently fixing it
        if selected_route and route != selected_route:
            route = "invalid"

        return {
            "route": route,
            "policy_id": result.get("policy_id", ""),
            "answer": result.get("answer", ""),
            "selected_route": selected_route,
            "retrieved_ids": [
                doc["policy_id"] for doc, _ in hits
            ],
            "context": context,
            "routing_raw": routing_raw,
            "raw": raw
        }

if __name__ == "__main__":
    engine = RAGEngine()

    question = (
        "I bought my speaker 40 days ago, "
        "but it is producing smoke. What should I do?"
    )

    hits = engine.retriever.retrieve(question, "UK", "en")

    for method in ["plain", "routed"]:
        result = engine.answer(
            question, "UK", "en", method, hits=hits
        )
        print(method, json.dumps(result, indent=2, ensure_ascii=False))
