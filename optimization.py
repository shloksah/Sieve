"""
Sieve — Stage 4: Optimization modes.

Four modes for selecting the best ruleset:
  - targets: meet specific precision/recall targets
  - maximize_precision: highest precision above a recall floor
  - maximize_recall: highest recall above a precision floor
  - frontier: sweep precision floors, return Pareto-optimal points
"""

import numpy as np

from utils import TargetNotAchievableError
from rules import proximity_match


def evaluate_rule_combination_fast(
    rules, match_matrix, term_to_idx, tokenized_texts, labels
):
    """Vectorized disjunction evaluation: doc matches if ANY rule fires."""
    n_docs = match_matrix.shape[0]
    combined = np.zeros(n_docs, dtype=bool)

    for rule in rules:
        if rule.rule_type == "boolean":
            preds = np.ones(n_docs, dtype=bool)
            if rule.include_any:
                idxs = [term_to_idx[t] for t in rule.include_any if t in term_to_idx]
                if idxs:
                    preds &= np.asarray(match_matrix[:, idxs].sum(axis=1)).ravel() > 0
                else:
                    preds[:] = False
            if rule.exclude_any:
                idxs = [term_to_idx[t] for t in rule.exclude_any if t in term_to_idx]
                if idxs:
                    excluded = np.asarray(match_matrix[:, idxs].sum(axis=1)).ravel() > 0
                    preds &= ~excluded
            combined |= preds

        elif rule.rule_type == "proximity":
            eligible = np.ones(n_docs, dtype=bool)
            if rule.exclude_any:
                idxs = [term_to_idx[t] for t in rule.exclude_any if t in term_to_idx]
                if idxs:
                    eligible &= ~(np.asarray(
                        match_matrix[:, idxs].sum(axis=1)
                    ).ravel() > 0)
            if " " not in rule.anchor_term and rule.anchor_term in term_to_idx:
                anchor_idx = term_to_idx[rule.anchor_term]
                anchor_present = np.asarray(
                    match_matrix[:, anchor_idx].todense()
                ).ravel() > 0
                eligible &= anchor_present
            preds = np.zeros(n_docs, dtype=bool)
            for i in np.where(eligible)[0]:
                if proximity_match(
                    tokenized_texts[i], rule.anchor_term,
                    rule.context_terms, rule.proximity_window,
                ):
                    preds[i] = True
            combined |= preds

    labels_arr = np.asarray(labels)
    tp = int(((combined) & (labels_arr == 1)).sum())
    fp = int(((combined) & (labels_arr == 0)).sum())
    fn = int(((~combined) & (labels_arr == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall, combined.astype(int)


def find_optimal_ruleset(
    candidate_rules, match_matrix, term_to_idx, tokenized, labels,
    mode="targets",
    target_precision=None, target_recall=None,
    min_precision=None, min_recall=None,
    max_rules=15,
):
    """
    Find a ruleset under different optimization modes.
    mode: "targets" | "maximize_precision" | "maximize_recall" | "frontier"
    """
    if not candidate_rules:
        raise TargetNotAchievableError(
            "No candidate rules available.", 0.0, 0.0, 0.0, 0.0,
        )

    max_p_all, max_r_all, _ = evaluate_rule_combination_fast(
        candidate_rules, match_matrix, term_to_idx, tokenized, labels
    )
    best_single_p = max((r.precision_estimate or 0) for r in candidate_rules)

    print(f"  Feasibility ceiling: best_single_precision={best_single_p:.3f}, "
          f"max_recall_all_rules={max_r_all:.3f}")

    if mode == "targets":
        return _mode_targets(
            candidate_rules, match_matrix, term_to_idx, tokenized, labels,
            target_precision, target_recall, max_rules,
            max_p_all, max_r_all, best_single_p,
        )
    elif mode == "maximize_precision":
        return _mode_maximize_precision(
            candidate_rules, match_matrix, term_to_idx, tokenized, labels,
            min_recall, max_rules, max_r_all,
        )
    elif mode == "maximize_recall":
        return _mode_maximize_recall(
            candidate_rules, match_matrix, term_to_idx, tokenized, labels,
            min_precision, max_rules, best_single_p,
        )
    elif mode == "frontier":
        return _mode_frontier(
            candidate_rules, match_matrix, term_to_idx, tokenized, labels,
            max_rules, best_single_p,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


def _mode_targets(
    rules, mm, t2i, tok, labels, target_p, target_r, max_rules,
    max_p_all, max_r_all, best_single_p,
):
    if target_p is None or target_r is None:
        raise ValueError("mode='targets' requires target_precision and target_recall")

    if max_r_all < target_r:
        raise TargetNotAchievableError(
            f"Target recall {target_r:.2f} unachievable. Ceiling={max_r_all:.3f}.",
            max_p_all, max_r_all, target_p, target_r,
        )
    if best_single_p < target_p:
        raise TargetNotAchievableError(
            f"Target precision {target_p:.2f} unachievable. Best single={best_single_p:.3f}.",
            best_single_p, max_r_all, target_p, target_r,
        )

    qualifying = sorted(
        [r for r in rules if (r.precision_estimate or 0) >= target_p],
        key=lambda r: (r.precision_estimate or 0, r.recall_estimate or 0),
        reverse=True,
    )
    selected, p, r = _greedy_meet_targets(
        qualifying, mm, t2i, tok, labels, target_p, target_r, max_rules,
    )
    if selected is None:
        raise TargetNotAchievableError(
            "No combination meets both targets.",
            max_p_all, max_r_all, target_p, target_r,
        )
    return _package_result(selected, p, r, mode="targets")


def _mode_maximize_precision(
    rules, mm, t2i, tok, labels, min_recall, max_rules, max_r_all,
):
    if min_recall is None:
        raise ValueError("mode='maximize_precision' requires min_recall")
    if max_r_all < min_recall:
        raise TargetNotAchievableError(
            f"Recall floor {min_recall:.2f} unachievable. Ceiling={max_r_all:.3f}.",
            0.0, max_r_all, 0.0, min_recall,
        )

    sorted_rules = sorted(
        rules, key=lambda r: (r.precision_estimate or 0), reverse=True,
    )

    best_selection, best_precision, best_recall = None, -1.0, -1.0
    selected = []
    for rule in sorted_rules:
        if len(selected) >= max_rules:
            break
        trial = selected + [rule]
        p, r, _ = evaluate_rule_combination_fast(trial, mm, t2i, tok, labels)
        selected = trial
        if r >= min_recall and p > best_precision:
            best_selection = list(selected)
            best_precision = p
            best_recall = r

    if best_selection is None:
        raise TargetNotAchievableError(
            f"Could not reach recall floor {min_recall:.2f} within {max_rules} rules.",
            0.0, 0.0, 0.0, min_recall,
        )
    return _package_result(
        best_selection, best_precision, best_recall, mode="maximize_precision",
    )


def _mode_maximize_recall(
    rules, mm, t2i, tok, labels, min_precision, max_rules, best_single_p,
):
    if min_precision is None:
        raise ValueError("mode='maximize_recall' requires min_precision")
    if best_single_p < min_precision:
        raise TargetNotAchievableError(
            f"Precision floor {min_precision:.2f} unachievable. "
            f"Best single={best_single_p:.3f}.",
            best_single_p, 0.0, min_precision, 0.0,
        )

    qualifying = [r for r in rules if (r.precision_estimate or 0) >= min_precision]
    qualifying = sorted(
        qualifying, key=lambda r: (r.recall_estimate or 0), reverse=True,
    )

    selected = []
    remaining = list(qualifying)
    best_p, best_r = 0.0, 0.0

    while remaining and len(selected) < max_rules:
        best_cand, best_gain, best_metrics = None, -1, None
        current_r = best_r

        for cand in remaining:
            p, r, _ = evaluate_rule_combination_fast(
                selected + [cand], mm, t2i, tok, labels
            )
            if p < min_precision:
                continue
            gain = r - current_r
            if gain > best_gain:
                best_gain = gain
                best_cand = cand
                best_metrics = (p, r)

        if best_cand is None or best_gain <= 0:
            break
        selected.append(best_cand)
        remaining.remove(best_cand)
        best_p, best_r = best_metrics

    if not selected:
        raise TargetNotAchievableError(
            f"No combination meets precision floor {min_precision:.2f}.",
            best_single_p, 0.0, min_precision, 0.0,
        )
    return _package_result(selected, best_p, best_r, mode="maximize_recall")


def _mode_frontier(rules, mm, t2i, tok, labels, max_rules, best_single_p):
    """Sweep precision floors and return Pareto-optimal points."""
    precision_floors = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98]
    frontier = []
    for floor in precision_floors:
        if floor > best_single_p:
            continue
        try:
            result = _mode_maximize_recall(
                rules, mm, t2i, tok, labels, floor, max_rules, best_single_p,
            )
            frontier.append({
                "precision_floor": floor,
                "achieved_precision": result["achieved_precision"],
                "achieved_recall": result["achieved_recall"],
                "n_rules": result["n_rules"],
                "selected_rules": result["selected_rules"],
                "inclusion_keywords": result["inclusion_keywords"],
                "exclusion_keywords": result["exclusion_keywords"],
            })
        except TargetNotAchievableError:
            continue

    if not frontier:
        raise TargetNotAchievableError(
            "No achievable points on the frontier.", 0.0, 0.0, 0.0, 0.0,
        )

    def f1(point):
        p, r = point["achieved_precision"], point["achieved_recall"]
        return 2 * p * r / (p + r) if (p + r) > 0 else 0

    best_point = max(frontier, key=f1)
    result = _package_result(
        best_point["selected_rules"],
        best_point["achieved_precision"],
        best_point["achieved_recall"],
        mode="frontier",
    )
    result["frontier"] = [
        {k: v for k, v in p.items() if k != "selected_rules"}
        for p in frontier
    ]
    return result


def _greedy_meet_targets(rules, mm, t2i, tok, labels, target_p, target_r, max_rules):
    selected = []
    remaining = list(rules)
    while remaining and len(selected) < max_rules:
        best_cand, best_gain, best_metrics = None, -1, None
        current_r = (
            evaluate_rule_combination_fast(selected, mm, t2i, tok, labels)[1]
            if selected else 0
        )
        for cand in remaining:
            p, r, _ = evaluate_rule_combination_fast(
                selected + [cand], mm, t2i, tok, labels
            )
            if p < target_p:
                continue
            gain = r - current_r
            if gain > best_gain:
                best_gain = gain
                best_cand = cand
                best_metrics = (p, r)
        if best_cand is None:
            break
        selected.append(best_cand)
        remaining.remove(best_cand)
        if best_metrics[1] >= target_r:
            return selected, best_metrics[0], best_metrics[1]
    if selected:
        p, r, _ = evaluate_rule_combination_fast(selected, mm, t2i, tok, labels)
        if p >= target_p and r >= target_r:
            return selected, p, r
    return None, None, None


def _package_result(selected, precision, recall, mode):
    final_inc, final_exc = set(), set()
    for rule in selected:
        final_inc.update(rule.include_any)
        final_inc.update(rule.include_all)
        if rule.anchor_term:
            final_inc.add(rule.anchor_term)
        final_inc.update(rule.context_terms)
        final_exc.update(rule.exclude_any)
    return {
        "mode": mode,
        "selected_rules": selected,
        "achieved_precision": round(precision, 4),
        "achieved_recall": round(recall, 4),
        "inclusion_keywords": sorted(final_inc),
        "exclusion_keywords": sorted(final_exc),
        "n_rules": len(selected),
    }
