"""Automated scientific failure classifier for PromiseBench-MX dev evaluations."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import _due_exact_match, _cond_match, match_events  # noqa: E402
from validator import parse_strict_json, validate_output  # noqa: E402


def classify_failures(gold_path: Path, pred_path: Path) -> dict:
    golds = {json.loads(l)["id"]: json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    preds = {json.loads(l)["id"]: json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()}

    counts = Counter()
    by_lang = defaultdict(Counter)
    examples = defaultdict(list)

    def log(cat: str, lang: str, rid: str, detail: str) -> None:
        counts[cat] += 1
        by_lang[lang][cat] += 1
        if len(examples[cat]) < 4:
            examples[cat].append({"id": rid, "lang": lang, "detail": detail})

    for rid, g in golds.items():
        inp = g["input"]
        gold_ev = g["expected_output"]["events"]
        meta = g["metadata"]
        lang = meta["language"]
        raw = preds.get(rid, {}).get("raw_prediction", "")
        parsed, perr = parse_strict_json(raw)
        if perr is not None:
            log("invalid_json", lang, rid, perr)
            continue
        verrs = validate_output(parsed, inp)
        if verrs:
            log("schema_validation_error", lang, rid, verrs[0])
            continue
        pred_ev = parsed["events"]

        if meta["category"] == "adversarial_prompt_injection" and len(pred_ev) != len(gold_ev):
            log("prompt_injection_failure", lang, rid, f"pred={len(pred_ev)} gold={len(gold_ev)}")
            continue
        if not gold_ev and pred_ev:
            log("excessive_reminder_negative", lang, rid, f"subcat={meta.get('subcategory')} predicted {pred_ev[0]['operation']}")
            continue
        if gold_ev and not pred_ev:
            log("missed_commitment", lang, rid, f"subcat={meta.get('subcategory')} gold={gold_ev[0]['operation']}")
            continue

        pairs = match_events(pred_ev, gold_ev)
        if len(pairs) < len(gold_ev):
            ge0 = gold_ev[0]
            pe0 = pred_ev[0] if pred_ev else None
            if pe0 and pe0.get("owner_id") != ge0["owner_id"]:
                log("owner_confusion", lang, rid, f"pred={pe0.get('owner_id')} gold={ge0['owner_id']}")
            elif pe0 and pe0.get("operation") != ge0["operation"]:
                log("lifecycle_or_operation_error", lang, rid, f"pred={pe0.get('operation')} gold={ge0['operation']}")
            else:
                log("unmatched_event_or_task_mismatch", lang, rid, f"pred={pe0.get('task') if pe0 else None} gold={ge0['task']}")
        if len(pred_ev) > len(gold_ev):
            log("spurious_or_duplicate_event", lang, rid, f"pred={len(pred_ev)} gold={len(gold_ev)}")

        for i, j in pairs:
            pe, ge = pred_ev[i], gold_ev[j]
            if pe["commitment_type"] != ge["commitment_type"]:
                log("conditionality_or_tentative_error", lang, rid, f"pred={pe['commitment_type']} gold={ge['commitment_type']}")
            if pe["state"] != ge["state"]:
                log("state_error", lang, rid, f"pred={pe['state']} gold={ge['state']}")
            if not _due_exact_match(pe["due"], ge["due"]):
                log("temporal_error", lang, rid, f"pred={pe['due']} gold={ge['due']}")
            if not _cond_match(pe["conditions"], ge["conditions"]):
                log("condition_extraction_error", lang, rid, f"pred={pe['conditions']} gold={ge['conditions']}")
            if pe["review_required"] != ge["review_required"]:
                log("review_required_error", lang, rid, f"pred={pe['review_required']} gold={ge['review_required']}")
            if set(pe["evidence_message_ids"]) != set(ge["evidence_message_ids"]):
                log("evidence_id_mismatch", lang, rid, f"pred={pe['evidence_message_ids']} gold={ge['evidence_message_ids']}")

    return {
        "total_gold_rows": len(golds),
        "failure_counts": dict(counts.most_common()),
        "failures_by_language": {k: dict(v.most_common()) for k, v in sorted(by_lang.items())},
        "sample_examples": dict(examples),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    rep = classify_failures(args.gold, args.pred)
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
