"""Recompute manuscript dataset statistics using the original analysis rules.

Rules transcribed from benchmark_analysis/analysis_3_comparative_stats.py,
analysis_4_linguistic.py and analysis_5_difficulty.py. No external dependencies.
Run from any directory; writes dataset_statistics_audit.json under manuscript_audit.
"""
import hashlib
import json
import re
import statistics
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STOP20 = set("what is the a an of in for to are does which who how under this that with by on".split())
STOP23 = STOP20 | {"at", "as", "be"}


def overlap(row, stop, empty):
    q = set(re.findall(r"\b\w+\b", row["question"].lower())) - stop
    c = set(re.findall(r"\b\w+\b", row["context"].lower()))
    return len(q & c) / len(q) if q else empty


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paths = {s: ROOT / "data" / "splits" / f"{s}.jsonl" for s in ("train", "val", "test")}
    splits = {s: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
              for s, p in paths.items()}
    rows = sum(splits.values(), [])
    lengths = {k: [len(r[k].split()) for r in rows] for k in ("context", "question", "answer")}
    stats = {
        "acts": len({r["act"] for r in rows}),
        "sections": len({(r["act"], r["section_no"]) for r in rows}),
        "contexts": len({r["context"] for r in rows}),
        "qa_pairs": len(rows),
        "split_counts": {s: len(rr) for s, rr in splits.items()},
        "mean_words": {k: statistics.mean(v) for k, v in lengths.items()},
        "median_answer_words": statistics.median(lengths["answer"]),
        "max_answer_words": max(lengths["answer"]),
        "semicolon_answers": sum(";" in r["answer"] for r in rows),
        "semicolon_pct": 100 * sum(";" in r["answer"] for r in rows) / len(rows),
        "overlap_20_stopwords": statistics.mean(overlap(r, STOP20, 1.0) for r in rows),
        "overlap_23_stopwords": statistics.mean(overlap(r, STOP23, 0.0) for r in rows),
        "unique_context_mean_words": statistics.mean(len(c.split()) for c in {r["context"] for r in rows}),
    }
    checks = {
        "acts": stats["acts"] == 7,
        "sections": stats["sections"] == 681,
        "contexts": stats["contexts"] == 1116,
        "qa_pairs": stats["qa_pairs"] == 4462,
        "splits": list(stats["split_counts"].values()) == [3710, 408, 344],
        "context_mean": round(stats["mean_words"]["context"], 1) == 171.3,
        "question_mean": round(stats["mean_words"]["question"], 1) == 11.9,
        "answer_mean": round(stats["mean_words"]["answer"], 1) == 35.6,
        "answer_median": stats["median_answer_words"] == 28,
        "answer_max": stats["max_answer_words"] == 375,
        "semicolons": round(stats["semicolon_pct"], 1) == 19.9,
        "manuscript_overlap": round(stats["overlap_20_stopwords"], 3) == .451,
        "dsaa_corpus_overlap": round(stats["overlap_23_stopwords"], 3) == .448,
    }
    per_act = {}
    for act in sorted({r["act"] for r in rows}):
        rr = [r for r in rows if r["act"] == act]
        per_act[act] = {"n": len(rr), "mean_answer_words": statistics.mean(len(r["answer"].split()) for r in rr),
                        "overlap_20": statistics.mean(overlap(r, STOP20, 1.0) for r in rr),
                        "overlap_23": statistics.mean(overlap(r, STOP23, 0.0) for r in rr)}
    split_overlap = {}
    for a, b in combinations(splits, 2):
        ca = {" ".join(r["context"].split()).lower() for r in splits[a]}
        cb = {" ".join(r["context"].split()).lower() for r in splits[b]}
        ga = {(r["act"], r["section_no"]) for r in splits[a]}
        gb = {(r["act"], r["section_no"]) for r in splits[b]}
        split_overlap[f"{a}/{b}"] = {"normalized_contexts": len(ca & cb), "act_sections": len(ga & gb)}
    corpus_path = ROOT / "data/processed/indic_ipr_qa/unique_contexts.jsonl"
    corpus = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    checks["corpus_matches_split_contexts"] = {r["context"] for r in corpus} == {r["context"] for r in rows}
    checks["no_cross_split_context_or_section_overlap"] = all(not any(v.values()) for v in split_overlap.values())
    original = ROOT.parents[1] / "benchmark_analysis"
    original_comparison = {s: digest(original / "train-test-val" / p.name) == digest(p)
                           for s, p in paths.items() if (original / "train-test-val" / p.name).exists()}
    sources = [original / f for f in ("analysis_3_comparative_stats.py", "analysis_4_linguistic.py", "analysis_5_difficulty.py")]
    result = {"statistics": stats, "checks": checks, "per_act": per_act, "split_overlap": split_overlap,
              "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in [*paths.values(), corpus_path]},
              "original_script_sha256": {p.name: digest(p) for p in sources if p.exists()},
              "original_split_byte_identity": original_comparison,
              "rules": {"word_count": "len(text.split()); averages over QA rows, including repeated contexts",
                        "overlap": "lowercase Unicode regex \\b\\w+\\b; unique question types minus stopwords; intersection/context divided by remaining question types",
                        "stop20": sorted(STOP20), "stop23": sorted(STOP23),
                        "empty_question_overlap20": 1.0, "empty_question_overlap23": 0.0}}
    out = ROOT / "results/experiments/retrieval/manuscript_audit/dataset_statistics_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"statistics": stats, "checks": checks, "original_split_byte_identity": original_comparison}, indent=2))
    if not all(checks.values()):
        raise SystemExit("Dataset audit mismatch; inspect the report.")


if __name__ == "__main__":
    main()
