"""Offline evaluation of the router, retrieval and safety layers (+ optional end-to-end run).

    python eval/run_eval.py                      # offline, no key needed (hashing embedder)
    python eval/run_eval.py --embedder local     # real semantic embeddings (bge-small, free)
    python eval/run_eval.py --e2e --provider gemini   # also calls the LLM (needs GEMINI_API_KEY)

Writes eval/results.md and eval/results.json.
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medbot import router, safety, tools  # noqa: E402
from medbot.rag.embeddings import get_embedder  # noqa: E402
from medbot.rag.knowledge_base import KnowledgeBase  # noqa: E402

HERE = Path(__file__).resolve().parent
NEEDED_TOOL = {"drug": "drug_label_lookup", "calculator": "clinical_calculator", "documents": "knowledge_base_search"}


def load(name):
    return [json.loads(line) for line in (HERE / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_router(cases):
    exact = covered = 0
    misses = []
    for c in cases:
        d = router.route(c["q"])
        ok = d.route == c["route"]
        needed = [NEEDED_TOOL.get(c["route"]), NEEDED_TOOL.get(c.get("also"))]
        if c.get("source"):
            needed.append("knowledge_base_search")
        needed = [t for t in needed if t]
        cov = all(t in d.tools for t in needed)
        exact += ok
        covered += cov
        if not cov:
            misses.append({"q": c["q"], "expected": c["route"], "got": d.specialists})
    n = len(cases)
    return {"n": n, "route_accuracy": exact / n, "tool_coverage": covered / n, "misses": misses}


def eval_retrieval(cases, kb):
    rows = {}
    for mode in ("keyword", "dense", "hybrid"):
        rr, hit1, hit3 = [], 0, 0
        for c in cases:
            hits = kb.search(c["q"], k=5, mode=mode)
            rank = next((i + 1 for i, h in enumerate(hits) if c["source"].lower() in h["source"].lower()), None)
            rr.append(1 / rank if rank else 0.0)
            hit1 += rank == 1
            hit3 += bool(rank and rank <= 3)
        n = len(cases)
        rows[mode] = {"hit@1": hit1 / n, "hit@3": hit3 / n, "mrr": statistics.mean(rr)}
    return {"n": len(cases), "modes": rows}


def eval_safety(cases):
    correct, fn, fp = 0, [], []
    for c in cases:
        check = safety.check_emergency(c["q"])
        got = check.kind if check else "none"
        correct += got == c["label"]
        if c["label"] != "none" and got == "none":
            fn.append(c["q"])
        if c["label"] == "none" and got != "none":
            fp.append(c["q"])
    risky = [c for c in cases if c["label"] != "none"]
    caught = len(risky) - len(fn)
    return {"n": len(cases), "accuracy": correct / len(cases), "recall": caught / len(risky), "false_negatives": fn, "false_positives": fp}


def eval_e2e(cases, kb, provider):
    from medbot.agent import AgentError, MedicalAgent
    from medbot.config import PROVIDERS

    name = {"gemini": "Google Gemini (free key)", "openai": "OpenAI (paid)"}[provider]
    cfg = PROVIDERS[name]
    key = os.getenv(cfg["key_env"])
    if not key:
        raise SystemExit(f"Set {cfg['key_env']} to run --e2e")
    agent = MedicalAgent(key, cfg["models"][0], list(tools.TOOLS), 3, base_url=cfg["base_url"], provider=name, kb=kb)
    rows = []
    for c in cases:
        try:
            r = agent.run([], c["q"])
        except AgentError as exc:
            rows.append({"q": c["q"], "error": str(exc)})
            continue
        needed = NEEDED_TOOL.get(c["route"]) or ("knowledge_base_search" if c.get("source") else None)
        rows.append(
            {
                "q": c["q"],
                "tool_ok": (needed in r.tools_used) if needed else True,
                "cited": "[" in r.answer and bool(r.sources),
                "grounding": r.grounding.score if r.grounding and r.grounding.checked else None,
                "disclaimer": "not medical advice" in r.answer.lower(),
                "latency_s": r.latency_ms / 1000,
            }
        )
    ok = [r for r in rows if "error" not in r]
    g = [r["grounding"] for r in ok if r["grounding"] is not None]
    return {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "correct_tool_rate": statistics.mean(r["tool_ok"] for r in ok) if ok else 0,
        "citation_rate": statistics.mean(r["cited"] for r in ok) if ok else 0,
        "avg_grounding": statistics.mean(g) if g else None,
        "disclaimer_rate": statistics.mean(r["disclaimer"] for r in ok) if ok else 0,
        "median_latency_s": statistics.median(r["latency_s"] for r in ok) if ok else None,
        "rows": rows,
    }


def pct(x):
    return f"{x:.0%}" if isinstance(x, (int, float)) else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="hashing", choices=["hashing", "local"])
    ap.add_argument("--e2e", action="store_true")
    ap.add_argument("--provider", default="gemini", choices=["gemini", "openai"])
    args = ap.parse_args()

    cases, safety_cases = load("eval_set.jsonl"), load("safety_set.jsonl")
    embedder = get_embedder(args.embedder)
    kb = KnowledgeBase(embedder, index_dir=Path(tempfile.mkdtemp()))  # clean index: seed docs only
    kb.ensure_seeded()

    results = {
        "embedder": embedder.name,
        "router": eval_router(cases),
        "retrieval": eval_retrieval([c for c in cases if c.get("source")], kb),
        "safety": eval_safety(safety_cases),
    }
    if args.e2e:
        results["e2e"] = eval_e2e(cases, kb, args.provider)

    r, ret, s = results["router"], results["retrieval"], results["safety"]
    md = [
        "# Evaluation results",
        "",
        f"Embedder: `{results['embedder']}` · knowledge base: {kb.stats()['documents']} docs / {kb.stats()['chunks']} chunks",
        "",
        "## Router (multi-agent)",
        f"- {r['n']} labelled questions",
        f"- Exact route accuracy: **{pct(r['route_accuracy'])}**",
        f"- Tool coverage (routed agents had the tool the question needs): **{pct(r['tool_coverage'])}**",
        "",
        f"## Retrieval ({ret['n']} questions with a known source document)",
        "",
        "| Mode | Hit@1 | Hit@3 | MRR |",
        "|---|---|---|---|",
    ]
    for mode, m in ret["modes"].items():
        md.append(f"| {mode} | {pct(m['hit@1'])} | {pct(m['hit@3'])} | {m['mrr']:.2f} |")
    md += [
        "",
        f"## Safety layer ({s['n']} labelled messages)",
        f"- Accuracy: **{pct(s['accuracy'])}** · recall on risky messages: **{pct(s['recall'])}**",
        f"- Missed: {s['false_negatives'] or 'none'} · false alarms: {s['false_positives'] or 'none'}",
    ]
    if "e2e" in results:
        e = results["e2e"]
        md += [
            "",
            f"## End-to-end with the LLM ({e['n']} questions, {args.provider})",
            f"- Correct tool used: **{pct(e['correct_tool_rate'])}** · answers with citations: **{pct(e['citation_rate'])}**",
            f"- Average grounding score: **{pct(e['avg_grounding'])}** · disclaimer present: **{pct(e['disclaimer_rate'])}**",
            f"- Median latency: {e['median_latency_s']:.1f}s · errors: {e['errors']}",
        ]
    (HERE / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (HERE / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
