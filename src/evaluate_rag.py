import argparse
import csv
import json
import time

import pandas as pd
from src.retrieve import ROOT
from src.rag import RAGEngine

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["dev", "test"], required=True)
args = parser.parse_args()

filename = "dev_cases.csv" if args.split == "dev" else "cases.csv"

with (ROOT / "eval" / filename).open(
    encoding="utf-8", newline=""
) as f:
    cases = list(csv.DictReader(f))

engine = RAGEngine()
results = []

path = ROOT / "eval" / f"rag_{args.split}.jsonl"

with path.open("w", encoding="utf-8") as f:

    for row in cases:
        hits = engine.retriever.retrieve(
            row["question"], row["market"], row["lang"]
        )

        for method in ["plain", "routed"]:
            start = time.perf_counter()

            output = engine.answer(
                row["question"],
                row["market"],
                row["lang"],
                method,
                hits=hits
            )

            result = {
                **row,
                **output,
                "method": method,
                "generation_seconds": time.perf_counter() - start,
                "route_correct": int(
                    output["route"] == row["expected_route"]
                ),
                "citation_correct": int(
                    output["policy_id"] == row["expected_policy_id"]
                    and output["policy_id"] in output["retrieved_ids"]
                )
            }

            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            results.append(result)

            print(row["case_id"], row["lang"], method,
                  output["route"], flush=True)

df = pd.DataFrame(results)

summary = df.groupby(["method", "lang"])[
    ["route_correct", "citation_correct", "generation_seconds"]
].mean()

print(summary)
summary.to_csv(
    ROOT / "eval" / f"rag_{args.split}_metrics.csv"
)

# Create a human-review sheet to fill in manually.
review = df[[
    "case_id", "lang", "market", "method",
    "question", "expected_route", "expected_policy_id",
    "route", "policy_id", "answer", "context"
]].copy()

review["human_correct"] = ""
review["human_grounded"] = ""

review.to_csv(
    ROOT / "eval" / f"human_{args.split}.csv",
    index=False
)
