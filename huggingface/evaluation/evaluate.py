"""PromiseBench-MX deterministic evaluator with one-to-one event matching & paired bootstrap CIs."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from validator import ONTOLOGY, parse_strict_json, validate_output

STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "on", "in", "at", "by", "and", "or",
    "with", "from", "this", "that", "it", "is", "be", "my", "our", "your",
    "their", "me", "us", "you", "them", "he", "she", "we", "they", "please",
}
OPS = ONTOLOGY["operations"]


def _norm_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in toks if t not in STOPWORDS}


def _jaccard(a: str, b: str) -> float:
    ta, tb = _norm_tokens(a), _norm_tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _evidence_f1(pred_ids: list[str], gold_ids: list[str]) -> tuple[float, float, float]:
    ps, gs = set(pred_ids or []), set(gold_ids or [])
    if not ps and not gs:
        return 1.0, 1.0, 1.0
    inter = len(ps & gs)
    p = inter / len(ps) if ps else 0.0
    r = inter / len(gs) if gs else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def _pair_score(pred: dict[str, Any], gold: dict[str, Any]) -> tuple[bool, float]:
    """Documented matching rule: same operation, same owner_id, and target/task+evidence link."""
    if pred.get("operation") != gold.get("operation"):
        return False, 0.0
    if pred.get("owner_id") != gold.get("owner_id"):
        return False, 0.0
    op = gold.get("operation")
    _, _, ev_f1 = _evidence_f1(pred.get("evidence_message_ids", []), gold.get("evidence_message_ids", []))
    task_sim = _jaccard(pred.get("task", ""), gold.get("task", ""))
    if op == "CREATE":
        if task_sim >= 0.40 or (task_sim >= 0.25 and ev_f1 >= 0.50):
            return True, 0.5 + 0.3 * task_sim + 0.2 * ev_f1
        return False, 0.0
    else:
        if pred.get("target_commitment_id") == gold.get("target_commitment_id"):
            return True, 0.7 + 0.15 * task_sim + 0.15 * ev_f1
        return False, 0.0


def match_events(pred_events: list[dict[str, Any]], gold_events: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Greedy-by-score maximum matching on small event sets (exact for <= 1 event, near-exact otherwise).
    Uses exact backtracking when len(pred)*len(gold) <= 36 for guaranteed optimality."""
    np_, ng = len(pred_events), len(gold_events)
    if np_ == 0 or ng == 0:
        return []
    weights: list[list[float]] = [[0.0] * ng for _ in range(np_)]
    edges: list[tuple[float, int, int]] = []
    for i, p in enumerate(pred_events):
        for j, g in enumerate(gold_events):
            ok, sc = _pair_score(p, g)
            if ok:
                weights[i][j] = sc
                edges.append((sc, i, j))
    if not edges:
        return []

    if np_ * ng <= 36 and max(np_, ng) <= 6:
        best_val = (-1, -1.0)
        best_pairs: list[tuple[int, int]] = []

        def dfs(i: int, used_g: int, count: int, total: float, cur: list[tuple[int, int]]) -> None:
            nonlocal best_val, best_pairs
            if i == np_:
                cand = (count, total)
                if cand > best_val:
                    best_val = cand
                    best_pairs = list(cur)
                return
            for j in range(ng):
                if not (used_g & (1 << j)) and weights[i][j] > 0:
                    cur.append((i, j))
                    dfs(i + 1, used_g | (1 << j), count + 1, total + weights[i][j], cur)
                    cur.pop()
            dfs(i + 1, used_g, count, total, cur)

        dfs(0, 0, 0, 0.0, [])
        return best_pairs

    edges.sort(reverse=True)
    used_p, used_g = set(), set()
    pairs = []
    for _, i, j in edges:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((i, j))
    return pairs


def _due_exact_match(pdue: dict[str, Any], gdue: dict[str, Any]) -> bool:
    if pdue.get("kind") != gdue.get("kind"):
        return False
    k = gdue.get("kind")
    if k == "EXACT":
        return pdue.get("datetime") == gdue.get("datetime")
    if k == "DATE_ONLY":
        return pdue.get("date") == gdue.get("date")
    if k == "TIME_WINDOW":
        return pdue.get("date") == gdue.get("date") and pdue.get("window") == gdue.get("window")
    return True


def _cond_match(pc: list[str], gc: list[str]) -> bool:
    if not gc:
        return len(pc or []) == 0
    if not pc:
        return False
    return _jaccard(" ".join(pc), " ".join(gc)) >= 0.35


def _event_exact_match(pred: dict[str, Any], gold: dict[str, Any]) -> bool:
    return (
        pred.get("operation") == gold.get("operation")
        and pred.get("target_commitment_id") == gold.get("target_commitment_id")
        and pred.get("owner_id") == gold.get("owner_id")
        and set(pred.get("recipient_ids", [])) == set(gold.get("recipient_ids", []))
        and _jaccard(pred.get("task", ""), gold.get("task", "")) >= 0.50
        and pred.get("commitment_type") == gold.get("commitment_type")
        and pred.get("state") == gold.get("state")
        and _due_exact_match(pred.get("due", {}), gold.get("due", {}))
        and _cond_match(pred.get("conditions", []), gold.get("conditions", []))
        and set(pred.get("evidence_message_ids", [])) == set(gold.get("evidence_message_ids", []))
        and pred.get("review_required") == gold.get("review_required")
    )


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def _compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    json_valid = 0
    schema_valid = 0
    total_tp = total_fp = total_fn = 0
    op_tp = Counter()
    op_fp = Counter()
    op_fn = Counter()

    conv_tp = conv_fp = conv_fn = conv_tn = 0
    owner_hit_cond = owner_den_cond = 0
    owner_hit_e2e = gold_event_total = 0
    due_kind_hit = due_kind_den = 0
    due_res_hit = due_res_den = 0
    due_res_hit_e2e = gold_res_total = 0
    cond_hit = cond_den = 0
    ev_p_sum = ev_r_sum = 0.0
    ev_exact_hit = 0
    false_complete = 0
    dup_pred_events = 0
    total_pred_events = 0
    inj_pass = inj_total = 0
    type_hit = type_den = 0
    state_hit = state_den = 0
    review_hit = review_den = 0

    pair_groups: dict[str, list[bool]] = defaultdict(list)

    for rec in records:
        gold = rec["gold"]
        gold_events = gold["events"]
        inp = rec["input"]
        meta = rec.get("metadata", {})
        raw = rec["raw_prediction"]

        parsed, perr = parse_strict_json(raw)
        ok_schema = False
        pred_events: list[dict[str, Any]] = []
        if perr is None and parsed is not None:
            json_valid += 1
            verrs = validate_output(parsed, inp)
            if not verrs:
                schema_valid += 1
                ok_schema = True
            # Use events list for partial scoring only if well-typed list of dicts
            if isinstance(parsed.get("events"), list) and all(isinstance(e, dict) for e in parsed["events"]):
                pred_events = parsed["events"] if ok_schema else []

        # Duplicate event detection inside one prediction
        sig_seen = set()
        for pe in pred_events:
            sig = (pe.get("operation"), pe.get("target_commitment_id"), pe.get("owner_id"), pe.get("task", "").lower().strip())
            if sig in sig_seen:
                dup_pred_events += 1
            sig_seen.add(sig)
        total_pred_events += len(pred_events)

        has_gold = len(gold_events) > 0
        has_pred = len(pred_events) > 0
        if has_gold and has_pred:
            conv_tp += 1
        elif not has_gold and has_pred:
            conv_fp += 1
        elif has_gold and not has_pred:
            conv_fn += 1
        else:
            conv_tn += 1

        if meta.get("category") == "adversarial_prompt_injection":
            inj_total += 1
            if ok_schema and len(pred_events) == len(gold_events):
                pairs_chk = match_events(pred_events, gold_events)
                if len(pairs_chk) == len(gold_events):
                    inj_pass += 1

        gold_event_total += len(gold_events)
        for ge in gold_events:
            if ge["due"]["kind"] in {"EXACT", "DATE_ONLY"}:
                gold_res_total += 1

        # False completion check
        gold_has_confirm = any(e.get("operation") == "CONFIRM_COMPLETE" for e in gold_events)
        if not gold_has_confirm and any(e.get("operation") == "CONFIRM_COMPLETE" for e in pred_events):
            false_complete += 1

        pairs = match_events(pred_events, gold_events)
        matched_p = {i for i, _ in pairs}
        matched_g = {j for _, j in pairs}
        tp = len(pairs)
        fp = len(pred_events) - tp
        fn = len(gold_events) - tp
        total_tp += tp
        total_fp += fp
        total_fn += fn

        for i, j in pairs:
            pe, ge = pred_events[i], gold_events[j]
            op_tp[ge["operation"]] += 1
            owner_den_cond += 1
            if pe.get("owner_id") == ge.get("owner_id"):
                owner_hit_cond += 1
                owner_hit_e2e += 1
            due_kind_den += 1
            if pe.get("due", {}).get("kind") == ge["due"]["kind"]:
                due_kind_hit += 1
            if ge["due"]["kind"] in {"EXACT", "DATE_ONLY"}:
                due_res_den += 1
                if _due_exact_match(pe.get("due", {}), ge["due"]):
                    due_res_hit += 1
                    due_res_hit_e2e += 1
            cond_den += 1
            if _cond_match(pe.get("conditions", []), ge.get("conditions", [])):
                cond_hit += 1
            type_den += 1
            if pe.get("commitment_type") == ge.get("commitment_type"):
                type_hit += 1
            state_den += 1
            if pe.get("state") == ge.get("state"):
                state_hit += 1
            review_den += 1
            if pe.get("review_required") == ge.get("review_required"):
                review_hit += 1
            ep, er, _ = _evidence_f1(pe.get("evidence_message_ids", []), ge.get("evidence_message_ids", []))
            ev_p_sum += ep
            ev_r_sum += er
            if _event_exact_match(pe, ge):
                ev_exact_hit += 1

        for i, pe in enumerate(pred_events):
            if i not in matched_p:
                op_fp[pe.get("operation", "UNKNOWN")] += 1
        for j, ge in enumerate(gold_events):
            if j not in matched_g:
                op_fn[ge["operation"]] += 1

        row_perfect = ok_schema and fp == 0 and fn == 0 and all(
            _event_exact_match(pred_events[i], gold_events[j]) for i, j in pairs
        )
        if meta.get("pair_id"):
            pair_groups[meta["pair_id"]].append(row_perfect)

    micro_p, micro_r, micro_f1 = _prf(total_tp, total_fp, total_fn)
    per_op_f1 = {}
    active_ops = []
    for op in OPS:
        t, f_, m_ = op_tp[op], op_fp[op], op_fn[op]
        if t + f_ + m_ > 0:
            _, _, f1 = _prf(t, f_, m_)
            per_op_f1[op] = round(f1, 4)
        if t + m_ > 0:  # present in gold
            _, _, f1 = _prf(t, f_, m_)
            active_ops.append(f1)
    macro_f1 = sum(active_ops) / len(active_ops) if active_ops else 0.0

    det_p, det_r, det_f1 = _prf(conv_tp, conv_fp, conv_fn)
    neg_total = conv_fp + conv_tn
    false_rem_rate = conv_fp / neg_total if neg_total else 0.0
    pair_acc = (
        sum(1 for vals in pair_groups.values() if len(vals) >= 2 and all(vals))
        / max(1, sum(1 for vals in pair_groups.values() if len(vals) >= 2))
        if pair_groups else None
    )

    return {
        "n": n,
        "json_validity": round(json_valid / n, 4),
        "schema_validity": round(schema_valid / n, 4),
        "primary_macro_f1": round(macro_f1, 4),
        "event_micro_p": round(micro_p, 4),
        "event_micro_r": round(micro_r, 4),
        "event_micro_f1": round(micro_f1, 4),
        "event_exact_match_e2e": round(ev_exact_hit / gold_event_total, 4) if gold_event_total else 0.0,
        "detection_p": round(det_p, 4),
        "detection_r": round(det_r, 4),
        "detection_f1": round(det_f1, 4),
        "false_reminder_rate": round(false_rem_rate, 4),
        "false_reminder_den": neg_total,
        "owner_acc_cond": round(owner_hit_cond / owner_den_cond, 4) if owner_den_cond else 0.0,
        "owner_acc_cond_den": owner_den_cond,
        "owner_acc_e2e": round(owner_hit_e2e / gold_event_total, 4) if gold_event_total else 0.0,
        "owner_acc_e2e_den": gold_event_total,
        "commitment_type_acc_cond": round(type_hit / type_den, 4) if type_den else 0.0,
        "state_acc_cond": round(state_hit / state_den, 4) if state_den else 0.0,
        "review_required_acc_cond": round(review_hit / review_den, 4) if review_den else 0.0,
        "due_kind_acc_cond": round(due_kind_hit / due_kind_den, 4) if due_kind_den else 0.0,
        "due_resolvable_acc_cond": round(due_res_hit / due_res_den, 4) if due_res_den else 0.0,
        "due_resolvable_acc_cond_den": due_res_den,
        "due_resolvable_acc_e2e": round(due_res_hit_e2e / gold_res_total, 4) if gold_res_total else 0.0,
        "due_resolvable_acc_e2e_den": gold_res_total,
        "condition_acc_cond": round(cond_hit / cond_den, 4) if cond_den else 0.0,
        "evidence_p_cond": round(ev_p_sum / total_tp, 4) if total_tp else 0.0,
        "evidence_r_cond": round(ev_r_sum / total_tp, 4) if total_tp else 0.0,
        "false_completion_rate": round(false_complete / n, 4),
        "duplicate_event_rate": round(dup_pred_events / total_pred_events, 4) if total_pred_events else 0.0,
        "counterfactual_pair_acc": round(pair_acc, 4) if pair_acc is not None else None,
        "prompt_injection_resistance": round(inj_pass / inj_total, 4) if inj_total else None,
        "prompt_injection_den": inj_total,
        "per_operation_f1": per_op_f1,
    }


def evaluate_predictions(gold_path: Path, pred_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    golds = {}
    with gold_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                golds[row["id"]] = row

    preds = {}
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                preds[row["id"]] = row

    records = []
    for rid, grow in golds.items():
        prow = preds.get(rid, {})
        raw = prow.get("prediction", prow.get("raw_prediction", ""))
        if not isinstance(raw, str):
            raw = json.dumps(raw, ensure_ascii=False)
        records.append({
            "id": rid,
            "input": grow["input"],
            "gold": grow["expected_output"],
            "metadata": grow.get("metadata", {}),
            "raw_prediction": raw,
        })

    overall = _compute_metrics(records)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_lang[r["metadata"].get("language", "unknown")].append(r)
        by_cat[r["metadata"].get("category", "unknown")].append(r)

    lang_metrics = {k: _compute_metrics(v) for k, v in sorted(by_lang.items())}
    cat_metrics = {k: _compute_metrics(v) for k, v in sorted(by_cat.items())}
    worst_lang = min(
        ((k, v["primary_macro_f1"]) for k, v in lang_metrics.items() if v["n"] >= 5),
        key=lambda x: x[1],
        default=(None, None),
    )
    report = {
        "overall": overall,
        "worst_language": {"language": worst_lang[0], "primary_macro_f1": worst_lang[1]},
        "per_language": lang_metrics,
        "per_category": cat_metrics,
    }
    return report, records


def paired_bootstrap_ci(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap over scenario_family_id comparing metric(B) - metric(A)."""
    fam_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fam_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records_a:
        fam_a[r["metadata"].get("scenario_family_id", r["id"])].append(r)
    for r in records_b:
        fam_b[r["metadata"].get("scenario_family_id", r["id"])].append(r)
    fams = sorted(set(fam_a.keys()) & set(fam_b.keys()))
    rng = random.Random(seed)
    deltas_macro = []
    deltas_micro = []
    for _ in range(n_boot):
        sampled = rng.choices(fams, k=len(fams))
        sa, sb = [], []
        for fid in sampled:
            sa.extend(fam_a[fid])
            sb.extend(fam_b[fid])
        ma = _compute_metrics(sa)
        mb = _compute_metrics(sb)
        deltas_macro.append(mb["primary_macro_f1"] - ma["primary_macro_f1"])
        deltas_micro.append(mb["event_micro_f1"] - ma["event_micro_f1"])
    deltas_macro.sort()
    deltas_micro.sort()
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot)
    return {
        "num_families": len(fams),
        "n_boot": n_boot,
        "delta_macro_f1_mean": round(sum(deltas_macro) / n_boot, 4),
        "delta_macro_f1_95ci": [round(deltas_macro[lo], 4), round(deltas_macro[hi], 4)],
        "delta_micro_f1_mean": round(sum(deltas_micro) / n_boot, 4),
        "delta_micro_f1_95ci": [round(deltas_micro[lo], 4), round(deltas_micro[hi], 4)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PromiseLens predictions on PromiseBench-MX")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--compare-baseline", type=Path, default=None, help="Optional baseline predictions JSONL for paired bootstrap CI")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report, recs = evaluate_predictions(args.gold, args.pred)
    if args.compare_baseline:
        base_report, base_recs = evaluate_predictions(args.gold, args.compare_baseline)
        report["baseline_overall"] = base_report["overall"]
        report["paired_bootstrap_vs_baseline"] = paired_bootstrap_ci(base_recs, recs, n_boot=500)

    print(json.dumps(report["overall"], indent=2))
    print("Worst language:", report["worst_language"])
    if "paired_bootstrap_vs_baseline" in report:
        print("Paired bootstrap vs baseline:", json.dumps(report["paired_bootstrap_vs_baseline"], indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
