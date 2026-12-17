import csv
from collections import Counter

from src.retrieve import ROOT, load_policies, retrieve

policies = load_policies()
total, hit1, hit3 = Counter(), Counter(), Counter()

with (ROOT / "eval" / "cases.csv").open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        lang, gold = row["lang"], row["expected_policy_id"]
        hits = retrieve(row["question"], row["market"], lang, policies)
        ids = [doc["policy_id"] for doc, _ in hits]
        total[lang] += 1
        hit1[lang] += ids[:1] == [gold]
        hit3[lang] += gold in ids
        if ids[:1] != [gold]:
            print(row["case_id"], lang, "expected:", gold, "retrieved:", ids)

for lang in sorted(total):
    n = total[lang]
    print(f"{lang}: Hit@1 {hit1[lang]}/{n} | Hit@3 {hit3[lang]}/{n}")
