import csv
from collections import Counter

from src.retrieve import ROOT, load_policies, retrieve
from src.retrieve_dense import DenseRetriever

policies = load_policies()
dense = DenseRetriever()

total = Counter()
hit1 = Counter()
hit3 = Counter()
details = []

with (ROOT / "eval" / "cases.csv").open(
    encoding="utf-8", newline=""
) as f:

    for row in csv.DictReader(f):
        q = row["question"]
        market = row["market"]
        lang = row["lang"]
        gold = row["expected_policy_id"]

        methods = {
            "BM25": retrieve(q, market, lang, policies),
            "Dense": dense.retrieve(q, market, lang)
        }

        for method, hits in methods.items():
            ids = [doc["policy_id"] for doc, _ in hits]
            key = (method, lang)

            total[key] += 1
            hit1[key] += ids[:1] == [gold]
            hit3[key] += gold in ids

            details.append({
                "case_id": row["case_id"],
                "lang": lang,
                "method": method,
                "gold_policy": gold,
                "retrieved_ids": "|".join(ids),
                "hit1": int(ids[:1] == [gold]),
                "hit3": int(gold in ids)
            })

for method, lang in sorted(total):
    key = (method, lang)
    n = total[key]

    print(
        f"{method:5} {lang}: "
        f"Hit@1={hit1[key]/n:.1%} | "
        f"Hit@3={hit3[key]/n:.1%}"
    )

with (ROOT / "eval" / "retrieval_comparison.csv").open(
    "w", encoding="utf-8", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=details[0].keys())
    writer.writeheader()
    writer.writerows(details)
