"""PromiseLens v1.0 dataset & output QA validator (zero required third-party deps)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "schema"
ONTOLOGY = json.loads((SCHEMA_DIR / "ontology.json").read_text(encoding="utf-8"))

VALID_OPS = set(ONTOLOGY["operations"])
VALID_TYPES = set(ONTOLOGY["commitment_types"])
VALID_STATES = set(ONTOLOGY["states"])
VALID_DUE_KINDS = set(ONTOLOGY["due_kinds"])
VALID_OP_STATES = {k: set(v) for k, v in ONTOLOGY["valid_operation_states"].items()}
VALID_TRANSITIONS = {k: set(v) for k, v in ONTOLOGY["valid_state_transitions"].items()}
VALID_WINDOWS = {"morning", "afternoon", "evening", "night", "after_lunch", "eod", "eow", None}

ISO_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?(Z|[+-]\d{2}:\d{2})$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

EVENT_REQUIRED_KEYS = {
    "operation",
    "target_commitment_id",
    "owner_id",
    "recipient_ids",
    "task",
    "commitment_type",
    "state",
    "due",
    "conditions",
    "evidence_message_ids",
    "review_required",
}
DUE_REQUIRED_KEYS = {"kind", "datetime", "date", "window", "expression", "timezone"}


def parse_strict_json(raw: str) -> tuple[Any | None, str | None]:
    """Strict JSON parse: rejects markdown fences, leading prose, or trailing garbage."""
    if not isinstance(raw, str):
        return None, "output_not_string"
    stripped = raw.strip()
    if not stripped:
        return None, "empty_output"
    if stripped.startswith("```") or not stripped.startswith("{") or not stripped.endswith("}"):
        return None, "non_raw_json_or_fence"
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc.msg}"
    if not isinstance(obj, dict):
        return None, "top_level_not_object"
    return obj, None


def validate_output(output: Any, input_obj: dict[str, Any] | None = None) -> list[str]:
    """Return list of validation error strings (empty list means valid)."""
    errors: list[str] = []
    if not isinstance(output, dict):
        return ["output must be a JSON object"]
    if set(output.keys()) != {"schema_version", "events"}:
        extra = set(output.keys()) - {"schema_version", "events"}
        missing = {"schema_version", "events"} - set(output.keys())
        if missing:
            errors.append(f"missing top-level keys: {sorted(missing)}")
        if extra:
            errors.append(f"unexpected top-level keys: {sorted(extra)}")
    if output.get("schema_version") != "1.0":
        errors.append(f"invalid schema_version: {output.get('schema_version')!r}")
    events = output.get("events")
    if not isinstance(events, list):
        errors.append("events must be a list")
        return errors

    participant_ids: set[str] | None = None
    msg_ids: set[str] | None = None
    existing_map: dict[str, dict[str, Any]] | None = None
    if input_obj is not None:
        participant_ids = {p["id"] for p in input_obj.get("participants", [])}
        msg_ids = {m["id"] for m in input_obj.get("messages", [])}
        existing_map = {c["id"]: c for c in input_obj.get("existing_commitments", [])}

    seen_non_create_targets: set[tuple[str, str]] = set()
    for idx, ev in enumerate(events):
        prefix = f"events[{idx}]"
        if not isinstance(ev, dict):
            errors.append(f"{prefix} must be an object")
            continue
        keys = set(ev.keys())
        missing = EVENT_REQUIRED_KEYS - keys
        extra = keys - EVENT_REQUIRED_KEYS
        if missing:
            errors.append(f"{prefix} missing keys: {sorted(missing)}")
        if extra:
            errors.append(f"{prefix} unexpected keys: {sorted(extra)}")

        op = ev.get("operation")
        if op not in VALID_OPS:
            errors.append(f"{prefix}.operation invalid: {op!r}")

        target_id = ev.get("target_commitment_id")
        if op == "CREATE":
            if target_id is not None:
                errors.append(f"{prefix}.target_commitment_id must be null for CREATE")
        elif op in VALID_OPS:
            if not isinstance(target_id, str) or not target_id:
                errors.append(f"{prefix}.target_commitment_id required string for {op}")
            elif existing_map is not None:
                if target_id not in existing_map:
                    errors.append(f"{prefix}.target_commitment_id invented/missing: {target_id!r}")
                else:
                    prev_state = existing_map[target_id].get("state")
                    new_state = ev.get("state")
                    if prev_state in VALID_TRANSITIONS and new_state not in VALID_TRANSITIONS[prev_state]:
                        errors.append(
                            f"{prefix} invalid state transition {prev_state} -> {new_state} for {target_id}"
                        )
            if isinstance(target_id, str):
                pair = (op, target_id)
                if pair in seen_non_create_targets:
                    errors.append(f"{prefix} duplicate operation {op} on {target_id}")
                seen_non_create_targets.add(pair)

        owner_id = ev.get("owner_id")
        if not isinstance(owner_id, str) or not owner_id:
            errors.append(f"{prefix}.owner_id must be non-empty string")
        elif participant_ids is not None and owner_id not in participant_ids:
            errors.append(f"{prefix}.owner_id unknown participant: {owner_id!r}")

        recips = ev.get("recipient_ids")
        if not isinstance(recips, list) or not all(isinstance(r, str) and r for r in recips):
            errors.append(f"{prefix}.recipient_ids must be list of non-empty strings")
        else:
            if len(recips) != len(set(recips)):
                errors.append(f"{prefix}.recipient_ids contains duplicates")
            if participant_ids is not None:
                unknown = set(recips) - participant_ids
                if unknown:
                    errors.append(f"{prefix}.recipient_ids unknown participants: {sorted(unknown)}")

        task = ev.get("task")
        if not isinstance(task, str) or not (2 <= len(task.strip()) <= 200):
            errors.append(f"{prefix}.task must be 2..200 chars")

        ctype = ev.get("commitment_type")
        if ctype not in VALID_TYPES:
            errors.append(f"{prefix}.commitment_type invalid: {ctype!r}")

        state = ev.get("state")
        if state not in VALID_STATES:
            errors.append(f"{prefix}.state invalid: {state!r}")
        elif op in VALID_OP_STATES and state not in VALID_OP_STATES[op]:
            errors.append(f"{prefix}.state {state!r} invalid for operation {op!r}")

        conds = ev.get("conditions")
        if not isinstance(conds, list) or not all(isinstance(c, str) and c.strip() for c in conds):
            errors.append(f"{prefix}.conditions must be list of non-empty strings")
        elif op == "CREATE" and ctype == "CONDITIONAL" and len(conds) == 0:
            errors.append(f"{prefix}.conditions cannot be empty when CREATE commitment_type=CONDITIONAL")
        elif op == "CREATE" and ctype == "CONDITIONAL" and state != "CONDITIONAL":
            errors.append(f"{prefix}.state must be CONDITIONAL for CREATE with commitment_type=CONDITIONAL")

        ev_ids = ev.get("evidence_message_ids")
        if not isinstance(ev_ids, list) or len(ev_ids) == 0 or not all(isinstance(m, str) and m for m in ev_ids):
            errors.append(f"{prefix}.evidence_message_ids must be non-empty list of strings")
        else:
            if len(ev_ids) != len(set(ev_ids)):
                errors.append(f"{prefix}.evidence_message_ids contains duplicates")
            if msg_ids is not None:
                unknown = set(ev_ids) - msg_ids
                if unknown:
                    errors.append(f"{prefix}.evidence_message_ids unknown messages: {sorted(unknown)}")

        if not isinstance(ev.get("review_required"), bool):
            errors.append(f"{prefix}.review_required must be boolean")

        due = ev.get("due")
        if not isinstance(due, dict):
            errors.append(f"{prefix}.due must be an object")
        else:
            dkeys = set(due.keys())
            if dkeys != DUE_REQUIRED_KEYS:
                errors.append(f"{prefix}.due keys mismatch: got {sorted(dkeys)}")
            kind = due.get("kind")
            dt = due.get("datetime")
            d = due.get("date")
            win = due.get("window")
            expr = due.get("expression")
            tz = due.get("timezone")
            if kind not in VALID_DUE_KINDS:
                errors.append(f"{prefix}.due.kind invalid: {kind!r}")
            if win not in VALID_WINDOWS:
                errors.append(f"{prefix}.due.window invalid: {win!r}")
            if expr is not None and not isinstance(expr, str):
                errors.append(f"{prefix}.due.expression must be string or null")
            if tz is not None and not isinstance(tz, str):
                errors.append(f"{prefix}.due.timezone must be string or null")
            if kind == "EXACT":
                if not isinstance(dt, str) or not ISO_DT_RE.match(dt):
                    errors.append(f"{prefix}.due.datetime must be ISO-8601 with offset for EXACT")
                else:
                    try:
                        datetime.fromisoformat(dt.replace("Z", "+00:00"))
                    except ValueError:
                        errors.append(f"{prefix}.due.datetime unparseable: {dt!r}")
                if tz is None:
                    errors.append(f"{prefix}.due.timezone should be non-null for EXACT")
            elif kind == "DATE_ONLY":
                if dt is not None:
                    errors.append(f"{prefix}.due.datetime must be null for DATE_ONLY")
                if not isinstance(d, str) or not ISO_DATE_RE.match(d):
                    errors.append(f"{prefix}.due.date must be YYYY-MM-DD for DATE_ONLY")
            elif kind == "TIME_WINDOW":
                if dt is not None:
                    errors.append(f"{prefix}.due.datetime must be null for TIME_WINDOW")
                if win is None:
                    errors.append(f"{prefix}.due.window must be non-null for TIME_WINDOW")
                if d is not None and (not isinstance(d, str) or not ISO_DATE_RE.match(d)):
                    errors.append(f"{prefix}.due.date must be YYYY-MM-DD or null for TIME_WINDOW")
            elif kind in {"RELATIVE_EVENT", "UNSPECIFIED", "AMBIGUOUS"}:
                if dt is not None:
                    errors.append(f"{prefix}.due.datetime must be null for {kind}")
            if kind == "AMBIGUOUS" and ev.get("review_required") is False:
                # Soft policy check: ambiguous deadlines should require review
                errors.append(f"{prefix}: due.kind=AMBIGUOUS requires review_required=true")

    return errors


def _conv_fingerprint(input_obj: dict[str, Any]) -> str:
    texts = [
        f"{m.get('speaker_id','')}:{' '.join(m.get('text','').lower().split())}"
        for m in input_obj.get("messages", [])
    ]
    joined = " || ".join(texts)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()


def validate_jsonl_dataset(path: Path) -> tuple[dict[str, Any], list[str]]:
    rows = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}:{lineno}: bad JSONL line ({exc})")

    lang_counts = Counter()
    script_counts = Counter()
    cat_counts = Counter()
    op_counts = Counter()
    pos_count = 0
    neg_count = 0
    prompt_lens = []
    comp_lens = []
    fps = set()
    dup_count = 0
    family_ids = set()

    for i, row in enumerate(rows):
        rid = row.get("id", f"row_{i}")
        meta = row.get("metadata", {})
        inp = row.get("input")
        exp = row.get("expected_output")
        if inp is None and "prompt" in row:
            inp, pe = parse_strict_json(row["prompt"])
            if pe:
                errors.append(f"{rid}: invalid input prompt JSON: {pe}")
        if exp is None and "completion" in row:
            exp, ce = parse_strict_json(row["completion"])
            if ce:
                errors.append(f"{rid}: invalid completion JSON: {ce}")
        if not isinstance(inp, dict):
            errors.append(f"{rid}: missing/invalid input object")
            continue
        row_errs = validate_output(exp, inp)
        for e in row_errs:
            errors.append(f"{rid}: {e}")

        fp = _conv_fingerprint(inp)
        if fp in fps:
            dup_count += 1
        fps.add(fp)

        family_ids.add(meta.get("scenario_family_id", rid))
        lang_counts[meta.get("language", "unknown")] += 1
        script_counts[meta.get("script", "unknown")] += 1
        cat_counts[meta.get("category", "unknown")] += 1
        events = exp.get("events", []) if isinstance(exp, dict) else []
        if events:
            pos_count += 1
            for ev in events:
                op_counts[ev.get("operation", "unknown")] += 1
        else:
            neg_count += 1
        prompt_lens.append(len(json.dumps(inp, ensure_ascii=False)))
        comp_lens.append(len(json.dumps(exp, ensure_ascii=False)))

    n = len(rows)
    stats = {
        "file": str(path),
        "num_rows": n,
        "unique_families": len(family_ids),
        "positive_rows": pos_count,
        "negative_rows": neg_count,
        "positive_share": round(pos_count / n, 4) if n else 0.0,
        "exact_conv_duplicates": dup_count,
        "error_count": len(errors),
        "languages": dict(lang_counts.most_common()),
        "scripts": dict(script_counts.most_common()),
        "categories": dict(cat_counts.most_common()),
        "operations": dict(op_counts.most_common()),
        "avg_input_chars": round(sum(prompt_lens) / n, 1) if n else 0.0,
        "max_input_chars": max(prompt_lens, default=0),
        "avg_output_chars": round(sum(comp_lens) / n, 1) if n else 0.0,
        "max_output_chars": max(comp_lens, default=0),
        "family_ids": family_ids,
        "fingerprints": fps,
    }
    return stats, errors


def check_split_leakage(split_stats: dict[str, dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    names = list(split_stats.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            fam_overlap = split_stats[a]["family_ids"] & split_stats[b]["family_ids"]
            fp_overlap = split_stats[a]["fingerprints"] & split_stats[b]["fingerprints"]
            if fam_overlap:
                issues.append(f"FAMILY LEAKAGE between {a} and {b}: {len(fam_overlap)} shared families")
            if fp_overlap:
                issues.append(f"EXACT CONV LEAKAGE between {a} and {b}: {len(fp_overlap)} shared conversations")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate PromiseLens JSONL splits")
    parser.add_argument("files", nargs="+", type=Path, help="JSONL files to validate")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    all_stats: dict[str, dict[str, Any]] = {}
    all_errors: dict[str, list[str]] = {}
    for path in args.files:
        stats, errs = validate_jsonl_dataset(path)
        all_stats[path.stem] = stats
        all_errors[path.stem] = errs

    leakage = check_split_leakage(all_stats) if len(all_stats) > 1 else []
    summary = {}
    for name, st in all_stats.items():
        clean = {k: v for k, v in st.items() if k not in {"family_ids", "fingerprints"}}
        summary[name] = clean
        print(f"=== {name} ===")
        print(json.dumps(clean, indent=2, ensure_ascii=False))
        if all_errors[name]:
            print(f"ERRORS ({len(all_errors[name])}):")
            for e in all_errors[name][:20]:
                print("  -", e)

    if leakage:
        print("=== SPLIT LEAKAGE ===")
        for item in leakage:
            print("  !", item)
    else:
        if len(all_stats) > 1:
            print("=== SPLIT LEAKAGE: NONE DETECTED ===")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps({"splits": summary, "leakage": leakage, "errors": all_errors}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    total_errs = sum(len(v) for v in all_errors.values()) + len(leakage)
    return 1 if total_errs > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
