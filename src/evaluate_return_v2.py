import argparse
import csv
import json
from time import perf_counter

from src.retrieve import ROOT

FLAGS = {"true": True, "false": False, "": None}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2"], required=True)
    version = parser.parse_args().version

    if version == "v1":
        from src.rag import RAGEngine
        engine = RAGEngine()

        def run(question, market, lang):
            return engine.answer(question, market, lang, "routed"), None
    else:
        from src.eligibility import check_return
        from src.extract_return_facts import extract_return_facts
        from src.local_llm import LocalLLM
        llm = LocalLLM("Qwen/Qwen2.5-1.5B-Instruct")

        def run(question, market, lang):
            facts, _ = extract_return_facts(llm, question)
            return check_return(market, **facts), facts

    with (ROOT / "eval" / "return_v2_cases.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        cases = list(csv.DictReader(f))

    records = []
    for case in cases:
        age = case["purchase_age_days"]
        gold_facts = {"purchase_age_days": int(age) if age else None}
        for field in ("unused", "original_packaging", "smoke", "overheating"):
            gold_facts[field] = FLAGS[case[field]]

        for lang in ("en", "fr"):
            start = perf_counter()
            error = None
            try:
                result, facts = run(case[f"question_{lang}"], case["market"], lang)
            except ValueError as exc:
                if version == "v1":
                    raise
                # Same fallback decision as the free-text Gradio app.
                result = {"route": "clarify", "policy_id": ""}
                facts = None
                error = str(exc)

            records.append({
                "case_id": case["case_id"],
                "lang": lang,
                "route": result["route"],
                "expected_route": case["expected_route"],
                "policy_id": result["policy_id"],
                "expected_policy_id": case["expected_policy_id"],
                "facts": facts,
                "gold_facts": gold_facts,
                "error": error,
                "seconds": perf_counter() - start,
            })

    output = ROOT / "eval" / f"return_{version}_results.jsonl"
    with output.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    for lang in ("en", "fr"):
        group = [r for r in records if r["lang"] == lang]
        n = len(group)
        routes = sum(r["route"] == r["expected_route"] for r in group)
        policies = sum(r["policy_id"] == r["expected_policy_id"] for r in group)
        seconds = sum(r["seconds"] for r in group) / n
        print(f"{version} {lang}: route {routes}/{n}, policy {policies}/{n}, "
              f"mean time {seconds:.2f} s")

        if version == "v2":
            valid = sum(r["facts"] is not None for r in group)
            exact = sum(r["facts"] == r["gold_facts"] for r in group)
            print(f"  Valid extractions: {valid}/{n}; all facts correct: {exact}/{n}")

    print(f"Details saved to {output}")

if __name__ == "__main__":
    main()
