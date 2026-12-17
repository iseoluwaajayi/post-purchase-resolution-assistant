import argparse
from collections import Counter
import json
from math import log1p
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]

def load_policies():
    path = ROOT / "data" / "policies.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]

def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[^\W_]+", text)

def retrieve(query, market, lang, policies, k=3):
    docs = [p for p in policies if p["market"] == market and p["lang"] == lang]
    terms = [Counter(tokens(p["text"])) for p in docs]
    if not terms:
        return []
    lengths = [sum(counts.values()) for counts in terms]
    avg_len = max(sum(lengths) / len(lengths), 1)
    scores = [0.0] * len(docs)
    for word in set(tokens(query)):
        df = sum(word in counts for counts in terms)
        if not df:
            continue
        idf = log1p((len(docs) - df + 0.5) / (df + 0.5))
        for i, counts in enumerate(terms):
            tf = counts[word]
            if tf:
                norm = 1.2 * (0.25 + 0.75 * lengths[i] / avg_len)
                scores[i] += idf * tf * 2.2 / (tf + norm)
    ranked = sorted(zip(scores, docs), key=lambda x: (-x[0], x[1]["policy_id"]))
    return [(doc, score) for score, doc in ranked if score > 0][:k]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--market", required=True, choices=["FR", "UK"])
    parser.add_argument("--lang", required=True, choices=["en", "fr"])
    parser.add_argument("query")
    args = parser.parse_args()
    hits = retrieve(args.query, args.market, args.lang, load_policies())
    for doc, score in hits:
        print(f'{doc["policy_id"]}  {score:.3f}  {doc["text"]}')
    if not hits:
        print("No matching policy.")
