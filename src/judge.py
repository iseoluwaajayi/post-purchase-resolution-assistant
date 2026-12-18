import argparse
import json

import pandas as pd
from src.retrieve import ROOT
from src.local_llm import LocalLLM, parse_json

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["dev", "test"], required=True)
args = parser.parse_args()

judge = LocalLLM("Qwen/Qwen2.5-3B-Instruct")

RUBRIC = """
You are evaluating an assistant for a fictional retailer.
Give two binary scores.
correct=1 if the predicted route matches the reference route
and the answer adequately addresses the question, including
any necessary follow-up question. Otherwise correct=0.
grounded=1 if all factual claims in the answer are supported
by the retrieved policies or customer facts, and the answer
is nonempty. Otherwise grounded=0.
Evaluate English and French equally.
Do not invent facts or introduce real consumer laws.
Return only JSON: {"correct":0,"grounded":0}
"""

records = []

with (ROOT / "eval" / f"rag_{args.split}.jsonl").open(
    encoding="utf-8"
) as f:

    for line in f:
        row = json.loads(line)

        prompt = (
            f'Question: {row["question"]}\n'
            f'Reference route: {row["expected_route"]}\n'
            f'Predicted route: {row["route"]}\n'
            f'Policies: {row["context"]}\n'
            f'Answer: {row["answer"]}'
        )

        raw = judge.generate(RUBRIC, prompt, max_new_tokens=60)
        score = parse_json(raw)

        records.append({
            "case_id": row["case_id"],
            "lang": row["lang"],
            "method": row["method"],
            "judge_correct": score.get("correct"),
            "judge_grounded": score.get("grounded"),
            "judge_raw": raw
        })

judged = pd.DataFrame(records)
judged.to_csv(
    ROOT / "eval" / f"judge_{args.split}.csv",
    index=False
)

human = pd.read_csv(
    ROOT / "eval" / f"human_{args.split}.csv"
)

merged = human.merge(
    judged,
    on=["case_id", "lang", "method"],
    validate="one_to_one"
)

for metric in ["correct", "grounded"]:

    h = merged[f"human_{metric}"]
    j = pd.to_numeric(
        merged[f"judge_{metric}"],
        errors="coerce"
    )

    valid = h.isin([0, 1]) & j.isin([0, 1])

    if valid.any():
        agreements = int((h[valid] == j[valid]).sum())
        n = int(valid.sum())

        print(
            f"{metric}: "
            f"{agreements}/{n} agreement "
            f"({agreements/n:.1%}); "
            f"{n}/{len(merged)} valid paired ratings"
        )

        print("Disagreements:")
        print(merged.loc[
            valid & (h != j),
            ["case_id", "lang", "method",
             f"human_{metric}", f"judge_{metric}"]
        ].to_string(index=False))
    else:
        print(f"{metric}: no valid paired ratings")
