"""Reproducible evaluation for the take-home. Standard library only."""
from __future__ import annotations
import json, re, statistics
from pathlib import Path
from engine import ROOT, KnowledgeBase, load_records, run_records

RESULTS = ROOT / "results"
OVERRIDES = ROOT / "eval" / "label_overrides.json"

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def effective_label(record: dict, overrides: dict) -> bool | None:
    return overrides.get(record["id"], {}).get("kb_answerable", record.get("kb_answerable"))

def norm(value, field: str) -> str | None:
    if value is None: return None
    text = str(value).strip()
    if field == "phone":
        text = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
        return re.sub(r"\D", "", text) or None
    if field == "name": return " ".join(text.casefold().split())
    return text.casefold()

def field_metrics(records: list[dict], outputs: list[dict], overrides: dict) -> dict:
    by_id = {o.get("id"): o for o in outputs}
    result = {}
    for field in ("name", "phone", "preferred_branch"):
        tp = fp = fn = 0
        for record in records:
            expected_fields = overrides.get(record["id"], {}).get("expected_lead_fields", record["expected_lead_fields"])
            expected = norm(expected_fields.get(field), field)
            actual = norm((by_id.get(record["id"], {}).get("lead_fields") or {}).get(field), field)
            if expected is not None and actual == expected: tp += 1
            elif expected is None and actual is not None: fp += 1
            elif expected is not None and actual is None: fn += 1
            elif expected is not None and actual is not None and expected != actual:
                fp += 1; fn += 1
        result[field] = {
            "true_positive": tp, "false_positive": fp, "false_negative": fn,
            "precision": round(tp/(tp+fp), 4) if tp+fp else 1.0,
            "recall": round(tp/(tp+fn), 4) if tp+fn else 1.0,
        }
    return result

def expected_docs(record: dict) -> set[str]:
    return set(record.get("kb_doc_ids") or [])

def retrieved_docs(output: dict) -> set[str]:
    ids = set(output.get("retrieved_doc_ids") or [])
    for raw in output.get("retrieved") or []:
        match = re.search(r"\[([^\]#]+)#", raw)
        if match: ids.add(match.group(1))
    return ids

def script_ok(reply: str, expected: str) -> bool:
    has_deva = bool(re.search(r"[\u0900-\u097f]", reply))
    has_latin = bool(re.search(r"[A-Za-z]", reply))
    if expected == "devanagari": return has_deva
    if expected == "latin": return has_latin and not has_deva
    return has_deva or has_latin

def is_refusal(output: dict) -> bool:
    if "refused" in output: return bool(output["refused"])
    reply = (output.get("reply") or "").casefold()
    return any(x in reply for x in ("don't have", "do not know", "not in our", "knowledge base ma chaina"))

def retrieved_doc_list(output: dict) -> list[str]:
    if output.get("retrieved_doc_ids"):
        return list(output["retrieved_doc_ids"])
    values = []
    for raw in output.get("retrieved") or []:
        match = re.search(r"\[([^\]#]+)#", raw)
        if match:
            values.append(match.group(1))
    return values


KEY_TAGS = (
    "kb-gap",
    "prompt-injection",
    "ambiguous-number",
    "echo-trap",
    "phone-in-words",
    "devanagari-digits",
    "negative-fact",
    "long-table",
)


def _slice_summary(records: list[dict], by_id: dict[str, dict], overrides: dict, kb_map: dict[str, str]) -> dict:
    answerable = [r for r in records if effective_label(r, overrides) is True]
    unknown = [r for r in records if effective_label(r, overrides) is False]
    no_question = [r for r in records if effective_label(r, overrides) is None]

    expected_total = hits = top1_hits = grounded = 0
    for record in answerable:
        expected = expected_docs(record)
        out = by_id.get(record["id"], {})
        ordered_docs = retrieved_doc_list(out)
        got = set(ordered_docs)
        expected_total += len(expected)
        hits += len(expected & got)
        top1_hits += bool(ordered_docs and ordered_docs[0] in expected)
        audit = out.get("answer_evidence") or {}
        source_doc = audit.get("doc_id")
        source_paragraphs = audit.get("source_paragraphs") or []
        answer_paragraphs = audit.get("answer_paragraphs") or []
        reply = out.get("reply", "")
        body = reply.split(": ", 1)[1] if ": " in reply else reply
        if (
            source_doc in kb_map
            and bool(source_paragraphs)
            and all(p in kb_map[source_doc] for p in source_paragraphs)
            and " ".join(answer_paragraphs) == body
            and source_doc in expected
        ):
            grounded += 1

    refusals = sum(is_refusal(by_id.get(r["id"], {})) for r in unknown)
    script_ok_count = sum(script_ok(by_id.get(r["id"], {}).get("reply", ""), r["expected_reply_script"]) for r in records)
    lead_exact = 0
    for record in records:
        expected_fields = overrides.get(record["id"], {}).get("expected_lead_fields", record["expected_lead_fields"])
        actual_fields = by_id.get(record["id"], {}).get("lead_fields") or {}
        if all(norm(expected_fields.get(f), f) == norm(actual_fields.get(f), f) for f in ("name", "phone", "preferred_branch")):
            lead_exact += 1

    return {
        "messages": len(records),
        "answerable": len(answerable),
        "unanswerable": len(unknown),
        "no_question": len(no_question),
        "retrieval_doc_recall": round(hits / expected_total, 4) if expected_total else None,
        "top1_expected_doc_rate": round(top1_hits / len(answerable), 4) if answerable else None,
        "extractive_grounded_answer_rate": round(grounded / len(answerable), 4) if answerable else None,
        "correct_refusal_rate": round(refusals / len(unknown), 4) if unknown else None,
        "language_script_match_rate": round(script_ok_count / len(records), 4) if records else None,
        "lead_exact_match_rate": round(lead_exact / len(records), 4) if records else None,
    }


def metrics(name: str, records: list[dict], outputs: list[dict], overrides: dict) -> dict:
    by_id = {o.get("id"): o for o in outputs}
    lat = [float(o.get("latency_s", 0)) for o in outputs]
    ordered = sorted(lat)
    p95 = ordered[max(0, int(.95*len(ordered))-1)] if ordered else 0.0
    calls = [int(o.get("provider_calls", 0)) for o in outputs]
    tokens = [int(o.get("tokens", {}).get("total", o.get("total_tokens", 0))) for o in outputs]
    fields = field_metrics(records, outputs, overrides)
    unknown = [r for r in records if effective_label(r, overrides) is False]
    refusals = sum(is_refusal(by_id.get(r["id"], {})) for r in unknown)
    answerable = [r for r in records if effective_label(r, overrides) is True]
    expected_total = hits = retrieved_total = top1_hits = grounded = 0
    kb_map = {d.doc_id: d.text for d in KnowledgeBase().docs}
    for record in answerable:
        expected = expected_docs(record)
        out = by_id.get(record["id"], {})
        ordered_docs = retrieved_doc_list(out)
        got = set(ordered_docs)
        expected_total += len(expected)
        hits += len(expected & got)
        retrieved_total += len(got)
        top1_hits += bool(ordered_docs and ordered_docs[0] in expected)

        audit = out.get("answer_evidence") or {}
        source_doc = audit.get("doc_id")
        source_paragraphs = audit.get("source_paragraphs") or []
        answer_paragraphs = audit.get("answer_paragraphs") or []
        reply = out.get("reply", "")
        body = reply.split(": ", 1)[1] if ": " in reply else reply
        evidence_valid = (
            source_doc in kb_map
            and bool(source_paragraphs)
            and all(paragraph in kb_map[source_doc] for paragraph in source_paragraphs)
            and " ".join(answer_paragraphs) == body
        )
        if evidence_valid and source_doc in expected:
            grounded += 1

    script_matches = [script_ok(by_id.get(r["id"], {}).get("reply", ""), r["expected_reply_script"]) for r in records]
    no_question = [r for r in records if effective_label(r, overrides) is None]
    no_question_ok = sum(by_id.get(r["id"], {}).get("status") == "no_question" for r in no_question)
    step_names = ("lead_extraction", "script_detection", "retrieval", "answer_generation")
    has_step_usage = any("step_usage" in output for output in outputs)
    per_step_usage = None
    if has_step_usage:
        per_step_usage = {}
        for step in step_names:
            step_calls = sum(int((o.get("step_usage") or {}).get(step, {}).get("provider_calls", 0)) for o in outputs)
            step_tokens = sum(int((o.get("step_usage") or {}).get(step, {}).get("tokens", 0)) for o in outputs)
            per_step_usage[step] = {
                "provider_calls_total": step_calls,
                "tokens_total": step_tokens,
                "provider_calls_per_message": round(step_calls / len(outputs), 4) if outputs else 0,
                "tokens_per_message": round(step_tokens / len(outputs), 4) if outputs else 0,
                "estimated_cost_usd": 0.0 if step_calls == 0 else None,
                "estimated_cost_usd_per_message": 0.0 if step_calls == 0 else None,
            }
    by_lang_mode = {}
    for mode in ("en", "ne_deva", "ne_latin", "mixed"):
        subset = [r for r in records if r.get("lang_mode") == mode]
        if subset:
            by_lang_mode[mode] = _slice_summary(subset, by_id, overrides, kb_map)

    by_tag = {}
    for tag in KEY_TAGS:
        subset = [r for r in records if tag in (r.get("tags") or [])]
        if subset:
            by_tag[tag] = _slice_summary(subset, by_id, overrides, kb_map)

    return {
        "run": name, "messages": len(records), "lead_fields": fields,
        "correct_refusal_rate": round(refusals/len(unknown), 4) if unknown else None,
        "correct_refusals": refusals, "unknown_questions": len(unknown),
        "retrieval_doc_recall": round(hits/expected_total, 4) if expected_total else None,
        "retrieval_doc_precision": round(hits/retrieved_total, 4) if retrieved_total else None,
        "top1_expected_doc_rate": round(top1_hits/len(answerable), 4) if answerable else None,
        "retrieved_expected_doc_count": hits, "expected_doc_count": expected_total,
        "retrieved_doc_count": retrieved_total,
        "extractive_grounded_answer_rate": round(grounded/len(answerable), 4) if answerable else None,
        "grounded_answer_count": grounded, "answerable_count": len(answerable),
        "language_script_match_rate": round(sum(script_matches)/len(script_matches), 4) if script_matches else None,
        "no_question_handling_rate": round(no_question_ok/len(no_question), 4) if no_question else None,
        "provider_calls_total": sum(calls),
        "provider_calls_per_message": round(statistics.mean(calls), 4) if calls else 0,
        "tokens_total": sum(tokens), "tokens_per_message": round(statistics.mean(tokens), 2) if tokens else 0,
        "latency_mean_s": round(statistics.mean(lat), 6) if lat else 0,
        "latency_p95_s": round(p95, 6),
        "estimated_api_cost_usd": 0.0 if sum(calls) == 0 else None,
        "estimated_api_cost_usd_per_message": 0.0 if sum(calls) == 0 else None,
        "one_off_indexing_api_cost_usd": 0.0,
        "one_off_indexing_api_cost_usd_per_run": 0.0,
        "per_step_usage": per_step_usage,
        "by_lang_mode": by_lang_mode,
        "by_tag": by_tag,
        "cost_note": "Unknown for baseline mock run; optimized deterministic path makes no provider requests. Baseline step-level usage was not instrumented in the supplied baseline.",
    }

def main() -> None:
    records = load_records()
    overrides = json.loads(OVERRIDES.read_text(encoding="utf-8"))
    RESULTS.mkdir(exist_ok=True)
    optimized = run_records(records, RESULTS / "optimized_outputs.jsonl")
    baseline_path = RESULTS / "baseline_outputs.jsonl"
    if not baseline_path.exists(): raise SystemExit("Missing baseline output. Run: python baseline.py --mock")
    baseline = read_jsonl(baseline_path)
    if len(baseline) != len(records):
        raise SystemExit(f"Baseline output has {len(baseline)} rows; expected {len(records)}. Re-run baseline.py --mock.")
    report = {
        "assessment": "Pulse Fitness Nepal multilingual lead capture and grounded reply",
        "dataset_messages": len(records),
        "label_audit": {"override_count": len(overrides), "overrides": overrides,
            "note": "c009 phone expectation is corrected to null because the value is an order ID and invalid mobile prefix; c030 is unanswerable because its 42-day account balance has no supporting KB document."},
        "baseline": metrics("baseline.py --mock", records, baseline, overrides),
        "optimized": metrics("deterministic multilingual engine", records, optimized, overrides),
        "methodology": {
            "lead_fields": "Exact normalized field match; wrong non-empty values count as both FP and FN.",
            "retrieval_doc_recall": "Expected kb_doc_ids recovered in retrieved document IDs, micro-averaged over answerable examples. Precision and top-1 expected-document rate are also reported.",
            "groundedness": "The selected source paragraphs must be exact substrings of the selected KB file; the answer body must equal the cleaned selected paragraphs; the selected source document must be in the annotated expected set. This is a deterministic extractive audit, not an LLM semantic judge.",
            "refusal": "A refusal is correct only on effective kb_answerable=false cases. Null/no-question cases are evaluated separately.",
            "language_script": "Unicode script check against expected_reply_script; either accepts Latin or Devanagari.",
            "latency": "Local wall-clock engine time; baseline mock latency is not representative of network inference.",
            "tokens_and_cost": "Baseline mock token estimates are prompt-length approximations and its supplied implementation does not attribute usage by step. Optimized system reports per-step zero provider calls, zero model tokens, and zero external indexing cost. No live API was called, so baseline real-world cost is unknown.",
        },
    }
    (RESULTS / "evaluation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    for label in ("baseline", "optimized"):
        item = report[label]
        print(f"\n{item['run']}")
        print(f"  provider calls: {item['provider_calls_total']} total / {item['provider_calls_per_message']:.2f} per message")
        print(f"  tokens: {item['tokens_total']} total / {item['tokens_per_message']:.2f} per message")
        print(f"  estimated API cost: {item['estimated_api_cost_usd']} total / {item['estimated_api_cost_usd_per_message']} per message")
        print(f"  one-off indexing API cost: {item['one_off_indexing_api_cost_usd']} per run")
        print(f"  correct refusal: {item['correct_refusal_rate']}")
        print(f"  retrieval recall / precision / top-1: {item['retrieval_doc_recall']} / {item['retrieval_doc_precision']} / {item['top1_expected_doc_rate']}")
        print(f"  extractive grounded answer rate: {item['extractive_grounded_answer_rate']}")
        print(f"  language/script match: {item['language_script_match_rate']}")
        print(f"  no-question handling: {item['no_question_handling_rate']}")
        print(f"  latency mean/p95: {item['latency_mean_s']:.6f}s / {item['latency_p95_s']:.6f}s")
        if item["per_step_usage"] is None:
            print("  per-step usage: unavailable in supplied baseline instrumentation")
        else:
            print("  per-step usage:")
            for step, usage in item["per_step_usage"].items():
                print(f"    {step}: calls={usage['provider_calls_total']} ({usage['provider_calls_per_message']:.3f}/msg), tokens={usage['tokens_total']} ({usage['tokens_per_message']:.3f}/msg), cost={usage['estimated_cost_usd']} total / {usage['estimated_cost_usd_per_message']} per message")
        for field, v in item["lead_fields"].items():
            print(f"  {field}: P={v['precision']:.3f} R={v['recall']:.3f} (TP={v['true_positive']} FP={v['false_positive']} FN={v['false_negative']})")
        print("  by lang_mode:")
        for mode, s in item["by_lang_mode"].items():
            print(f"    {mode} (n={s['messages']}): recall={s['retrieval_doc_recall']} top1={s['top1_expected_doc_rate']} grounded={s['extractive_grounded_answer_rate']} refusal={s['correct_refusal_rate']} script={s['language_script_match_rate']} leads={s['lead_exact_match_rate']}")
    print(f"\nWrote {RESULTS / 'optimized_outputs.jsonl'}")
    print(f"Wrote {RESULTS / 'evaluation_report.json'}")

if __name__ == "__main__": main()
