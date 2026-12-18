import numpy as np
from sentence_transformers import SentenceTransformer

from src.retrieve import load_policies

class DenseRetriever:
    def __init__(self):
        self.policies = load_policies()
        self.model = SentenceTransformer(
            "intfloat/multilingual-e5-small",
            device="cpu"
        )

        passages = [
            "passage: " + p["text"]
            for p in self.policies
        ]

        self.embeddings = self.model.encode(
            passages,
            normalize_embeddings=True
        )

    def retrieve(self, query, market, lang, k=3):
        q = self.model.encode(
            ["query: " + query],
            normalize_embeddings=True
        )[0]

        indices = [
            i for i, p in enumerate(self.policies)
            if p["market"] == market and p["lang"] == lang
        ]

        if not indices:
            return []

        scores = self.embeddings[indices] @ q

        ranked = sorted(
            zip(scores, indices),
            key=lambda x: (
                -x[0],
                self.policies[x[1]]["policy_id"]
            )
        )

        return [
            (self.policies[i], float(score))
            for score, i in ranked[:k]
        ]

if __name__ == "__main__":
    retriever = DenseRetriever()

    hits = retriever.retrieve(
        "Mon enceinte ne produit plus aucun son.",
        "FR", "fr"
    )

    for doc, score in hits:
        print(doc["policy_id"], round(score, 3))
