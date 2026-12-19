"""Run the original eight questions and retain evidence for each outcome."""
import argparse
import csv
import json
import re
from pathlib import Path
from time import perf_counter

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from cloudintel_config import MODEL, ROOT, groq_key, load_encoder
from cloudintel_store import open_collection, retrieve

EVAL = ROOT / "evaluation"
FALLBACK = "I could not find sufficient information in the knowledge base."


def replay(question, selected, chain):
    if not selected:
        return {"status": "no_evidence", "answer": FALLBACK, "sources": []}
    context = "\n\n".join(f"[{i}] {r['metadata']['title']}\n{r['content']}"
                          for i, r in enumerate(selected, 1))
    message = chain.invoke({"context": context, "question": question})
    raw = message.content.strip()
    refs = sorted({int(i) for i in re.findall(r"\[(\d+)\]", raw)})
    if raw == FALLBACK:
        status = "model_abstained"
    elif not refs or min(refs) < 1 or max(refs) > len(selected):
        status = "invalid_citations"
    else:
        status = "answered"
    return {"status": status, "raw_answer": raw, "finish_reason": message.response_metadata.get("finish_reason"),
            "answer": raw if status == "answered" else FALLBACK, "sources": refs if status == "answered" else []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-replay", action="store_true")
    args = parser.parse_args()
    cases = json.loads((EVAL / "questions.json").read_text())
    collection, encoder = open_collection(), load_encoder()
    key = groq_key()
    if args.baseline_replay:
        messages = json.loads((EVAL / "baseline_prompt.json").read_text())
        chain = (ChatPromptTemplate.from_messages([tuple(m) for m in messages])
                 | ChatGroq(model=MODEL, api_key=key, temperature=0.1, max_tokens=1024, timeout=30, max_retries=0)) if key else None
        generate = replay
    else:
        from cloudintel_rag import answer_from_chunks, make_chain
        chain = make_chain(key) if key else None
        generate = answer_from_chunks
    run = EVAL / ("baseline_replay" if args.baseline_replay else "current")
    run.mkdir(exist_ok=True)
    rows = []
    traces = []
    for case in cases:
        question = case["question"]
        start = perf_counter()
        selected, candidates = retrieve(question, collection, encoder)
        try:
            if selected and chain is None:
                raise ValueError("Missing Groq credential")
            response = generate(question, selected, chain)
        except Exception as exc:
            response = {"status": "api_error", "error_type": type(exc).__name__,
                        "http_status": getattr(exc, "status_code", None), "answer": "", "sources": []}
        elapsed = perf_counter() - start
        categories = sorted({r["metadata"]["category"] for r in selected})
        rows.append({"question": question, "in_domain": bool(case["expected"]),
                     "retrieved_categories": categories,
                     "hit_at_5": bool(set(case["expected"]) & set(categories)) if case["expected"] else None,
                     "answered": response["status"] == "answered", "has_citations": bool(response["sources"]),
                     "latency_seconds": round(elapsed, 3), "status": response["status"], "answer": response["answer"]})
        traces.append({"question": question,
                       "candidates": [{k:r[k] for k in ("chunk_id","similarity","distance")} for r in candidates],
                       "context": [{k:r[k] for k in ("chunk_id","similarity","metadata","content")} for r in selected],
                       "response": response})
        print(response["status"], response.get("error_type", ""), question, flush=True)
    with (run / "results.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (run / "trace.json").write_text(json.dumps(traces, ensure_ascii=False, indent=2), encoding="utf-8")
    inside = [r for r in rows if r["in_domain"]]
    outside = [r for r in rows if not r["in_domain"]]
    complete = all(r["status"] != "api_error" for r in rows)
    metrics = {"source_hit_at_5": sum(r["hit_at_5"] for r in inside)/len(inside),
               "answer_rate": sum(r["answered"] for r in inside)/len(inside) if complete else None,
               "citation_coverage": sum(r["has_citations"] for r in inside)/len(inside) if complete else None,
               "out_of_domain_rejection": sum(r["status"] in {"no_evidence","model_abstained"} for r in outside)/len(outside),
               "mean_latency_seconds": sum(r["latency_seconds"] for r in rows)/len(rows) if complete else None,
               "api_errors": sum(r["status"] == "api_error" for r in rows)}
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    if not complete:
        raise SystemExit("Evaluation incomplete. See trace.json for provider error types.")


if __name__ == "__main__":
    main()
