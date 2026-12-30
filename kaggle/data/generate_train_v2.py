"""Generate targeted Run 2 training set (2,000 rows, 0 dupes, 0 dev/test/challenge leakage)
directly driven by PromiseLens-4B-MX Run 1 dev failure_analysis.py findings.

Targets:
- Worst languages: ml-en (0.431), multi (0.461), kn-en (0.522), ar-en (0.563), te-en (0.584)
- Excessive false reminders (22.8% overall, 83% ar-en sarcasm, 50% kn-en)
- Weak lifecycle ops (UPDATE 0.33, PROPOSE_UPDATE 0.59, CONFIRM_COMPLETE 0.62, MARK_CLAIMED_COMPLETE 0.71)
- Missing closing `}` & missing due.timezone / invalid due.window enums on schema errors
- Counterfactual pairs (0.407 overall; 0.0 on ar-en/es-en/kn-en/ml-en/ta-en)
- Temporal ambiguity (kn-en 'ivathu sanje', ar-en 'ba3d el client call', hi-en ambiguous 'kal')
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "evaluation"))

import generate_dataset as gd  # noqa: E402
from validator import _conv_fingerprint  # noqa: E402


def main() -> None:
    rng = random.Random(2026)

    # Load ALL existing eval fingerprints so Run 2 has ZERO cross-split leakage!
    eval_fps = set()
    for sp in ("dev.jsonl", "test.jsonl", "challenge.jsonl"):
        p = ROOT / "benchmark" / sp
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                eval_fps.add(_conv_fingerprint(json.loads(line)["input"]))

    # Target weights driven directly by Run 1 dev failures
    lang_weights = {
        "ml-en": 0.13,
        "kn-en": 0.13,
        "te-en": 0.13,
        "ar-en": 0.13,
        "ta-en": 0.11,
        "multi": 0.11,
        "hi-en": 0.10,
        "en": 0.08,
        "es-en": 0.08,
    }
    langs = list(lang_weights.keys())
    lw = [lang_weights[k] for k in langs]

    cat_weights = {
        "negative_hard_negative": 0.30,
        "lifecycle_dependencies": 0.25,
        "conditional_tentative": 0.17,
        "temporal_reasoning_ambiguity": 0.14,
        "creation_explicit_implicit": 0.06,
        "multi_owner_cross_platform": 0.05,
        "adversarial_prompt_injection": 0.03,
    }
    cats = list(cat_weights.keys())
    cw = [cat_weights[k] for k in cats]

    seen_fps = set(eval_fps)
    rows = []
    idx = 1
    target = 2000
    while len(rows) < target:
        lang = rng.choices(langs, weights=lw)[0]
        cat = rng.choices(cats, weights=cw)[0]
        batch = gd._gen_row(rng, "trainv2", idx, lang, cat, gd.TASKS_TRAIN)
        idx += 1
        batch_fps = [_conv_fingerprint(r["input"]) for r in batch]
        if any(fp in seen_fps for fp in batch_fps):
            continue
        if len(set(batch_fps)) != len(batch_fps):
            continue
        if len(rows) + len(batch) > target:
            continue
        seen_fps.update(batch_fps)
        rows.extend(batch)

    rng.shuffle(rows)
    sys_prompt = (ROOT / "schema" / "system_prompt.txt").read_text(encoding="utf-8").strip()

    full_path = ROOT / "data" / "train_v2_2000.jsonl"
    adapt_path = ROOT / "data" / "adaption_train_v2_2000.jsonl"
    with full_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with adapt_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "prompt": f"{sys_prompt}\n\nINPUT:\n{json.dumps(r['input'], ensure_ascii=False)}",
                "completion": json.dumps(r["expected_output"], ensure_ascii=False),
            }, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} rows -> {full_path.name} & {adapt_path.name}")
    print("Langs:", dict(Counter(r["metadata"]["language"] for r in rows).most_common()))
    print("Cats:", dict(Counter(r["metadata"]["category"] for r in rows).most_common()))
    print("Ops:", dict(Counter(e["operation"] for r in rows for e in r["expected_output"]["events"]).most_common()))


if __name__ == "__main__":
    main()
