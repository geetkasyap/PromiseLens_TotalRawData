"""Lightweight CLI replay demo showing PromiseLens v1.0 JSON events -> deterministic reminder scheduler.

Usage:
  python demo/replay_demo.py --pred results/finetuned_dev.jsonl --gold benchmark/dev.jsonl --limit 8
  python demo/replay_demo.py --gold benchmark/dev.jsonl --limit 6   # preview gold contract end-to-end
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "inference"))
sys.path.insert(0, str(ROOT / "evaluation"))
from scheduler import schedule_events  # noqa: E402
from validator import parse_strict_json, validate_output  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()

    golds = [json.loads(l) for l in args.gold.read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = {}
    if args.pred:
        for l in args.pred.read_text(encoding="utf-8").splitlines():
            if l.strip():
                row = json.loads(l)
                preds[row["id"]] = row.get("raw_prediction", row.get("prediction", ""))

    # Pick diverse showcase examples across languages & categories
    picked = []
    seen = set()
    for r in golds:
        key = (r["metadata"]["language"], r["metadata"]["category"])
        if r["metadata"]["language"] not in {x["metadata"]["language"] for x in picked} or key not in seen:
            picked.append(r)
            seen.add(key)
        if len(picked) >= args.limit:
            break

    print("=" * 72)
    print("PromiseLens v1.0 — Multilingual Commitment -> Deterministic Reminder Demo")
    print("=" * 72)
    for r in picked:
        rid = r["id"]
        inp = r["input"]
        meta = r["metadata"]
        print(f"\n[{rid}] lang={meta['language']} | category={meta['category']} | tz={inp['timezone']} | channel={inp['channel']}")
        for m in inp["messages"]:
            qt = f" (quoted: {m['quoted_text'][:50]}...)" if m.get("quoted_text") else ""
            print(f"  {m['speaker_id']} @ {m['timestamp']}: {m['text']}{qt}")
        if args.pred:
            raw = preds.get(rid, "")
            obj, perr = parse_strict_json(raw)
            verrs = validate_output(obj, inp) if perr is None else [perr]
            if verrs:
                print(f"  [MODEL INVALID] {verrs[:2]}")
                continue
        else:
            obj = r["expected_output"]
        actions = schedule_events(obj, inp["current_user_id"], inp.get("scheduling_policy"))
        if not actions:
            print("  -> Scheduler: NO REMINDER (correctly ignored non-commitment)")
        for a in actions:
            print(f"  -> Scheduler: {a['action']} | owner={a['owner_id']} | task='{a['task']}' | trigger={a['trigger_at']} | review={a['review_required']} ({a['reason']})")


if __name__ == "__main__":
    main()
