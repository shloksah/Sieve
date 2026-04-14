"""
Sieve — Two-Stage NLP Classifier for Financial Text Data
=========================================================
Keyword rule mining pipeline with six stages:
  1. Log-odds with Dirichlet prior (term discovery)
  2. Co-occurrence safety check (prune colliding terms)
  3. Vectorized rule generation (fast boolean + proximity matching)
  4. Optimization modes: targets / maximize_precision / maximize_recall / frontier
  5. Train/test evaluation
  6. Snowflake POSIX regex export (dollar-quoted, ready for production)

Designed to be run cell-by-cell in a Jupyter notebook. Each stage stores its
outputs in named variables that downstream stages consume, so you can re-run
individual stages without redoing earlier work.

Usage:
    See the NOTEBOOK ENTRY POINT section at the bottom for the recommended
    cell-by-cell flow. Or call `run_pipeline(df, ...)` for an end-to-end run.
"""

import io
import json
import re
import contextlib
from dataclasses import dataclass, asdict, field
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split


# =============================================================================
# UTILITIES
# =============================================================================

class EmptyStageError(Exception):
    """Raised when a stage produces no usable output."""
    pass


class TargetNotAchievableError(Exception):
    """Raised when no rule combination can hit the requested precision/recall."""
    def __init__(self, message, best_precision, best_recall,
                 target_precision, target_recall):
        super().__init__(message)
        self.best_precision = best_precision
        self.best_recall = best_recall
        self.target_precision = target_precision
        self.target_recall = target_recall


def safe_list(x):
    """Return empty list for None, or the list itself."""
    return x if x is not None else []


def describe_terms(terms, label, max_show=20):
    """Pretty-print a list of terms with truncation."""
    terms = safe_list(terms)
    print(f"{label}: {len(terms)} terms")
    if not terms:
        print("  (none)")
        return
    for t in terms[:max_show]:
        print(f"  • {t}")
    if len(terms) > max_show:
        print(f"  ... and {len(terms) - max_show} more")


def clean_input_data(df, text_col, label_col):
    """Drop rows with null text or null labels. Return cleaned df."""
    n_before = len(df)
    df = df.copy()
    df = df[df[text_col].notna()]
    df = df[df[label_col].notna()]
    df[text_col] = df[text_col].astype(str).str.strip()
    df = df[df[text_col] != ""]
    df[label_col] = df[label_col].astype(int)
    n_after = len(df)
    if n_before != n_after:
        print(f"  Dropped {n_before - n_after} rows with null/empty text or label")
    return df


# =============================================================================
# STAGE 1: LOG-ODDS WITH INFORMATIVE DIRICHLET PRIOR
# =============================================================================

def log_odds_dirichlet(
    texts_target, texts_background, texts_prior=None,
    ngram_range=(1, 3), min_df=5, max_df=0.95, stop_words="english",
):
    """
    Monroe, Colaresi & Quinn (2008) log-odds with informative Dirichlet prior.
    Surfaces terms genuinely discriminative between target and background,
    down-weighting common words via the prior.
    """
    if texts_prior is None:
        texts_prior = texts_target + texts_background

    vectorizer = CountVectorizer(
        ngram_range=ngram_range, min_df=min_df, max_df=max_df,
        stop_words=stop_words, lowercase=True,
    )
    vectorizer.fit(texts_prior)
    vocab = vectorizer.get_feature_names_out()

    counts_target = np.asarray(vectorizer.transform(texts_target).sum(axis=0)).ravel()
    counts_bg = np.asarray(vectorizer.transform(texts_background).sum(axis=0)).ravel()
    counts_prior = np.asarray(vectorizer.transform(texts_prior).sum(axis=0)).ravel()

    n_target, n_bg, n_prior = counts_target.sum(), counts_bg.sum(), counts_prior.sum()
    alpha = counts_prior.astype(float)
    alpha_0 = n_prior

    log_odds_target = np.log(
        (counts_target + alpha) / (n_target + alpha_0 - counts_target - alpha)
    )
    log_odds_bg = np.log(
        (counts_bg + alpha) / (n_bg + alpha_0 - counts_bg - alpha)
    )
    delta = log_odds_target - log_odds_bg
    var = 1.0 / (counts_target + alpha) + 1.0 / (counts_bg + alpha)
    z_scores = delta / np.sqrt(var)

    results = pd.DataFrame({
        "term": vocab,
        "z_score": z_scores,
        "count_target": counts_target,
        "count_background": counts_bg,
    }).sort_values("z_score", ascending=False).reset_index(drop=True)

    return results, vectorizer


def filter_useful_unigrams(results_df, min_ratio=5.0, min_target_count=20):
    """
    Keep multi-token phrases unconditionally; drop weak unigrams that don't
    show a strong target/background ratio.
    """
    def is_useful(row):
        if " " in row["term"]:
            return True
        t = row["count_target"]
        b = row["count_background"] + 1
        return t >= min_target_count and (t / b) >= min_ratio

    return results_df[results_df.apply(is_useful, axis=1)].reset_index(drop=True)


# =============================================================================
# STAGE 2: CO-OCCURRENCE SAFETY CHECK
# =============================================================================

def check_cooccurrence(
    texts, inclusion_terms, exclusion_terms, vectorizer,
    max_cooccurrence_rate=0.10,
):
    """
    For each (inclusion, exclusion) pair, compute P(exclusion | inclusion).
    Flags pairs that co-occur too often — these are dangerous because the
    exclusion term would nuke real positives.
    """
    X_binary = (vectorizer.transform(texts) > 0).astype(int)
    vocab = vectorizer.get_feature_names_out()
    term_to_idx = {t: i for i, t in enumerate(vocab)}

    inc_valid = [t for t in inclusion_terms if t in term_to_idx]
    exc_valid = [t for t in exclusion_terms if t in term_to_idx]

    if not inc_valid or not exc_valid:
        return pd.DataFrame(columns=[
            "inclusion", "exclusion", "n_both", "n_inclusion",
            "n_exclusion", "p_exc_given_inc", "p_inc_given_exc", "safe_pair"
        ])

    inc_matrix = X_binary[:, [term_to_idx[t] for t in inc_valid]]
    exc_matrix = X_binary[:, [term_to_idx[t] for t in exc_valid]]

    cooc = (inc_matrix.T @ exc_matrix).toarray()
    inc_doc_freq = np.asarray(inc_matrix.sum(axis=0)).ravel()
    exc_doc_freq = np.asarray(exc_matrix.sum(axis=0)).ravel()

    rows = []
    for i, inc_term in enumerate(inc_valid):
        for j, exc_term in enumerate(exc_valid):
            n_both = cooc[i, j]
            n_inc = inc_doc_freq[i]
            n_exc = exc_doc_freq[j]
            p_ei = n_both / n_inc if n_inc > 0 else 0.0
            p_ie = n_both / n_exc if n_exc > 0 else 0.0
            rows.append({
                "inclusion": inc_term,
                "exclusion": exc_term,
                "n_both": int(n_both),
                "n_inclusion": int(n_inc),
                "n_exclusion": int(n_exc),
                "p_exc_given_inc": round(p_ei, 3),
                "p_inc_given_exc": round(p_ie, 3),
                "safe_pair": p_ei <= max_cooccurrence_rate,
            })

    return pd.DataFrame(rows).sort_values(
        "p_exc_given_inc", ascending=False
    ).reset_index(drop=True)


def recommend_safe_keywords(cooc_df, min_safe_ratio=0.9):
    """Return inclusion/exclusion terms that rarely collide with the other list."""
    if cooc_df.empty:
        return (
            pd.DataFrame(columns=["inclusion", "safety_score"]),
            pd.DataFrame(columns=["exclusion", "safety_score"]),
        )
    inc_safety = (
        cooc_df.groupby("inclusion")["safe_pair"].mean()
        .reset_index().rename(columns={"safe_pair": "safety_score"})
        .sort_values("safety_score", ascending=False)
    )
    exc_safety = (
        cooc_df.groupby("exclusion")["safe_pair"].mean()
        .reset_index().rename(columns={"safe_pair": "safety_score"})
        .sort_values("safety_score", ascending=False)
    )
    return (
        inc_safety[inc_safety["safety_score"] >= min_safe_ratio],
        exc_safety[exc_safety["safety_score"] >= min_safe_ratio],
    )


# =============================================================================
# STAGE 3: RULE GENERATION (VECTORIZED)
# =============================================================================

@dataclass
class KeywordRule:
    rule_id: str
    rule_type: str  # "boolean" or "proximity"
    include_any: list = field(default_factory=list)
    include_all: list = field(default_factory=list)
    exclude_any: list = field(default_factory=list)
    proximity_window: Optional[int] = None
    anchor_term: Optional[str] = None
    context_terms: list = field(default_factory=list)
    precision_estimate: Optional[float] = None
    recall_estimate: Optional[float] = None
    support: Optional[int] = None

    def to_dict(self):
        return asdict(self)


def tokenize(text):
    return re.findall(r"\b\w+[\w\-]*\b", text.lower())


def proximity_match(tokens, anchor, context, window):
    """True if anchor and any context term appear within `window` tokens."""
    anchor_tokens = anchor.split()
    n = len(tokens)
    a_len = len(anchor_tokens)
    positions = [
        i for i in range(n - a_len + 1)
        if tokens[i:i + a_len] == anchor_tokens
    ]
    if not positions:
        return False
    for pos in positions:
        start = max(0, pos - window)
        end = min(n, pos + a_len + window)
        window_slice = " ".join(tokens[start:end])
        if any(ctx in window_slice for ctx in context):
            return True
    return False


def build_match_matrix(texts, vectorizer):
    """Build binary doc-term matrix for fast rule evaluation."""
    X = vectorizer.transform(texts)
    return (X > 0).astype(np.int8), vectorizer.get_feature_names_out()


def evaluate_boolean_rule_fast(rule, match_matrix, term_to_idx, labels):
    """Vectorized boolean rule evaluation using sparse matrix lookups."""
    n_docs = match_matrix.shape[0]
    preds = np.ones(n_docs, dtype=bool)

    if rule.include_any:
        idxs = [term_to_idx[t] for t in rule.include_any if t in term_to_idx]
        if not idxs:
            return 0.0, 0.0, 0
        preds &= np.asarray(match_matrix[:, idxs].sum(axis=1)).ravel() > 0

    if rule.include_all:
        idxs = [term_to_idx[t] for t in rule.include_all if t in term_to_idx]
        if len(idxs) != len(rule.include_all):
            return 0.0, 0.0, 0
        preds &= np.asarray(match_matrix[:, idxs].sum(axis=1)).ravel() == len(idxs)

    if rule.exclude_any:
        idxs = [term_to_idx[t] for t in rule.exclude_any if t in term_to_idx]
        if idxs:
            excluded = np.asarray(match_matrix[:, idxs].sum(axis=1)).ravel() > 0
            preds &= ~excluded

    preds_int = preds.astype(int)
    labels_arr = np.asarray(labels)
    tp = int(((preds_int == 1) & (labels_arr == 1)).sum())
    fp = int(((preds_int == 1) & (labels_arr == 0)).sum())
    fn = int(((preds_int == 0) & (labels_arr == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall, int(preds_int.sum())


def evaluate_proximity_rule_fast(
    rule, tokenized_texts, match_matrix, term_to_idx, labels
):
    """Proximity rule evaluation with exclusion + anchor pruning."""
    n_docs = len(tokenized_texts)
    labels_arr = np.asarray(labels)

    eligible = np.ones(n_docs, dtype=bool)
    if rule.exclude_any:
        idxs = [term_to_idx[t] for t in rule.exclude_any if t in term_to_idx]
        if idxs:
            excluded = np.asarray(match_matrix[:, idxs].sum(axis=1)).ravel() > 0
            eligible &= ~excluded

    if " " not in rule.anchor_term and rule.anchor_term in term_to_idx:
        anchor_idx = term_to_idx[rule.anchor_term]
        anchor_present = np.asarray(
            match_matrix[:, anchor_idx].todense()
        ).ravel() > 0
        eligible &= anchor_present

    preds = np.zeros(n_docs, dtype=int)
    for i in np.where(eligible)[0]:
        if proximity_match(
            tokenized_texts[i], rule.anchor_term,
            rule.context_terms, rule.proximity_window,
        ):
            preds[i] = 1

    tp = int(((preds == 1) & (labels_arr == 1)).sum())
    fp = int(((preds == 1) & (labels_arr == 0)).sum())
    fn = int(((preds == 0) & (labels_arr == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall, int(preds.sum())


def generate_rules(
    safe_inclusions, safe_exclusions, texts, labels, vectorizer,
    min_precision=0.85, min_support=10, proximity_window=10,
):
    """Generate candidate rules from safe inclusion/exclusion terms."""
    match_matrix, vocab = build_match_matrix(texts, vectorizer)
    term_to_idx = {t: i for i, t in enumerate(vocab)}
    tokenized = [tokenize(t) for t in texts]

    rules = []
    multi_token_inc = [t for t in safe_inclusions if " " in t]
    unigram_inc = [t for t in safe_inclusions if " " not in t]

    # Phrase rules — one per multi-token inclusion term
    for i, phrase in enumerate(multi_token_inc):
        if phrase not in term_to_idx:
            continue
        rule = KeywordRule(
            rule_id=f"phrase_{i:03d}",
            rule_type="boolean",
            include_any=[phrase],
            exclude_any=list(safe_exclusions),
        )
        p, r, s = evaluate_boolean_rule_fast(rule, match_matrix, term_to_idx, labels)
        rule.precision_estimate = round(p, 3)
        rule.recall_estimate = round(r, 3)
        rule.support = s
        if p >= min_precision and s >= min_support:
            rules.append(rule)

    # Proximity rules — strong unigram anchors with context windows
    strong_anchors = [t for t in unigram_inc if len(t) > 3]
    context_pool = multi_token_inc + [t for t in unigram_inc if t not in strong_anchors]

    for i, anchor in enumerate(strong_anchors):
        rule = KeywordRule(
            rule_id=f"prox_{i:03d}",
            rule_type="proximity",
            anchor_term=anchor,
            context_terms=context_pool[:20],
            proximity_window=proximity_window,
            exclude_any=list(safe_exclusions),
        )
        p, r, s = evaluate_proximity_rule_fast(
            rule, tokenized, match_matrix, term_to_idx, labels
        )
        rule.precision_estimate = round(p, 3)
        rule.recall_estimate = round(r, 3)
        rule.support = s
        if p >= min_precision and s >= min_support:
            rules.append(rule)

    return rules, match_matrix, term_to_idx, tokenized


# =============================================================================
# STAGE 4: OPTIMIZATION MODES
# =============================================================================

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


# =============================================================================
# STAGE 6: SNOWFLAKE POSIX REGEX EXPORT
# =============================================================================

def _escape_for_posix(term):
    """Escape regex metacharacters; convert whitespace to flexible \\s+."""
    escaped = re.escape(term)
    escaped = escaped.replace(r"\ ", " ")
    escaped = re.sub(r"\s+", r"\\s+", escaped)
    return escaped


def _build_word_bounded_alternation(terms):
    """Wrap each term in \\b...\\b and OR them together."""
    if not terms:
        return None
    parts = [f"\\b{_escape_for_posix(t)}\\b" for t in terms]
    return "(" + "|".join(parts) + ")"


def _proximity_rule_to_regex(rule, chars_per_token=6):
    """Flatten a proximity rule into bidirectional anchor-context patterns."""
    if not rule.context_terms:
        return []
    max_gap = rule.proximity_window * chars_per_token
    anchor_pat = f"\\b{_escape_for_posix(rule.anchor_term)}\\b"
    ctx_parts = [f"\\b{_escape_for_posix(c)}\\b" for c in rule.context_terms]
    ctx_pat = "(" + "|".join(ctx_parts) + ")"
    forward = f"{anchor_pat}.{{0,{max_gap}}}{ctx_pat}"
    backward = f"{ctx_pat}.{{0,{max_gap}}}{anchor_pat}"
    return [forward, backward]


def export_snowflake_regex(result, chars_per_token=6):
    """
    Build two POSIX ERE regex strings for Snowflake:
      - inclusion_regex: matches if any inclusion phrase or proximity pattern hits
      - exclusion_regex: matches if any exclusion keyword hits

    Use in Snowflake with dollar-quoted literals:
      WHERE REGEXP_LIKE(text, $$<inclusion_regex>$$, 'i')
        AND NOT REGEXP_LIKE(text, $$<exclusion_regex>$$, 'i')
    """
    boolean_inc_terms = set()
    proximity_patterns = []
    for rule in result["selected_rules"]:
        if rule.rule_type == "boolean":
            boolean_inc_terms.update(rule.include_any)
            boolean_inc_terms.update(rule.include_all)
        elif rule.rule_type == "proximity":
            proximity_patterns.extend(
                _proximity_rule_to_regex(rule, chars_per_token=chars_per_token)
            )
    inclusion_parts = []
    if boolean_inc_terms:
        bool_alt = _build_word_bounded_alternation(sorted(boolean_inc_terms))
        if bool_alt:
            inclusion_parts.append(bool_alt)
    inclusion_parts.extend(proximity_patterns)

    if not inclusion_parts:
        inclusion_regex = None
    elif len(inclusion_parts) == 1:
        inclusion_regex = inclusion_parts[0]
    else:
        inclusion_regex = "(" + "|".join(inclusion_parts) + ")"

    exclusion_regex = _build_word_bounded_alternation(result["exclusion_keywords"])
    return inclusion_regex, exclusion_regex


def validate_snowflake_regex(inclusion_regex, exclusion_regex, texts, labels):
    """Compile regexes with Python re and validate against test set."""
    inc_re = re.compile(inclusion_regex, re.IGNORECASE) if inclusion_regex else None
    exc_re = re.compile(exclusion_regex, re.IGNORECASE) if exclusion_regex else None
    preds = []
    for text in texts:
        matched = bool(inc_re.search(text)) if inc_re else False
        if matched and exc_re and exc_re.search(text):
            matched = False
        preds.append(int(matched))
    preds = np.array(preds)
    labels_arr = np.asarray(labels)
    tp = int(((preds == 1) & (labels_arr == 1)).sum())
    fp = int(((preds == 1) & (labels_arr == 0)).sum())
    fn = int(((preds == 0) & (labels_arr == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return round(precision, 4), round(recall, 4)


def emit_snowflake_sql(inclusion_regex, exclusion_regex,
                       table="financial_text_data", text_col="text"):
    """Produce ready-to-paste SQL in both dollar-quoted and single-quoted forms."""
    inc_escaped = inclusion_regex.replace("\\", "\\\\") if inclusion_regex else None
    exc_escaped = exclusion_regex.replace("\\", "\\\\") if exclusion_regex else None

    if exclusion_regex:
        dollar_sql = f"""-- DOLLAR-QUOTED VERSION (recommended — paste as-is)
SELECT *
FROM {table}
WHERE REGEXP_LIKE({text_col}, $${inclusion_regex}$$, 'i')
  AND NOT REGEXP_LIKE({text_col}, $${exclusion_regex}$$, 'i');"""
        quoted_sql = f"""-- SINGLE-QUOTED VERSION (use only if dollar quoting unavailable)
SELECT *
FROM {table}
WHERE REGEXP_LIKE({text_col}, '{inc_escaped}', 'i')
  AND NOT REGEXP_LIKE({text_col}, '{exc_escaped}', 'i');"""
    else:
        dollar_sql = f"""-- DOLLAR-QUOTED VERSION (recommended — paste as-is)
SELECT *
FROM {table}
WHERE REGEXP_LIKE({text_col}, $${inclusion_regex}$$, 'i');"""
        quoted_sql = f"""-- SINGLE-QUOTED VERSION (use only if dollar quoting unavailable)
SELECT *
FROM {table}
WHERE REGEXP_LIKE({text_col}, '{inc_escaped}', 'i');"""

    return dollar_sql, quoted_sql


# =============================================================================
# END-TO-END PIPELINE
# =============================================================================

def run_pipeline(
    df,
    text_col="text",
    label_col="is_swiftpay",
    mode="frontier",
    target_precision=None,
    target_recall=None,
    min_precision=None,
    min_recall=None,
    test_size=0.3,
    random_state=42,
    ngram_range=(1, 3),
    min_df=5,
    z_threshold=2.58,
    unigram_min_ratio=5.0,
    unigram_min_count=20,
    max_cooccurrence_rate=0.10,
    min_safe_ratio=0.9,
    min_rule_precision=0.85,
    min_rule_support=10,
    proximity_window=10,
    max_rules=15,
    output_path="sieve_rules.json",
    chars_per_token=6,
    table_name="financial_text_data",
):
    """End-to-end pipeline. For interactive use, prefer running stages cell-by-cell."""
    print("=" * 70)
    print(f"SIEVE PIPELINE — mode={mode}")
    print("=" * 70)

    df = clean_input_data(df, text_col, label_col)
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state,
        stratify=df[label_col],
    )
    print(f"\nData split: {len(train_df)} train / {len(test_df)} test")

    train_texts = train_df[text_col].tolist()
    train_labels = train_df[label_col].tolist()
    test_texts = test_df[text_col].tolist()
    test_labels = test_df[label_col].tolist()
    texts_target = train_df.loc[train_df[label_col] == 1, text_col].tolist()
    texts_bg = train_df.loc[train_df[label_col] == 0, text_col].tolist()

    # Stage 1
    print("\n[Stage 1] Log-odds with Dirichlet prior...")
    log_odds_df, vectorizer = log_odds_dirichlet(
        texts_target, texts_bg, ngram_range=ngram_range, min_df=min_df,
    )
    log_odds_df = filter_useful_unigrams(
        log_odds_df, min_ratio=unigram_min_ratio, min_target_count=unigram_min_count,
    )
    top_inc = log_odds_df[log_odds_df["z_score"] > z_threshold]["term"].tolist()
    top_exc = log_odds_df[log_odds_df["z_score"] < -z_threshold]["term"].tolist()
    print(f"  Inclusions: {len(top_inc)}, Exclusions: {len(top_exc)}")
    if not top_inc:
        raise EmptyStageError("No inclusion candidates. Lower z_threshold or min_df.")

    # Stage 2
    print("\n[Stage 2] Co-occurrence safety check...")
    if not top_exc:
        safe_inc, safe_exc = list(top_inc), []
    else:
        cooc_df = check_cooccurrence(
            train_texts, top_inc, top_exc, vectorizer,
            max_cooccurrence_rate=max_cooccurrence_rate,
        )
        safe_inc_df, safe_exc_df = recommend_safe_keywords(cooc_df, min_safe_ratio=min_safe_ratio)
        safe_inc = safe_inc_df["inclusion"].tolist() if not safe_inc_df.empty else []
        safe_exc = safe_exc_df["exclusion"].tolist() if not safe_exc_df.empty else []
    print(f"  Safe inclusions: {len(safe_inc)}, Safe exclusions: {len(safe_exc)}")
    if not safe_inc:
        raise EmptyStageError("No safe inclusions. Loosen max_cooccurrence_rate or min_safe_ratio.")

    # Stage 3
    print("\n[Stage 3] Generating candidate rules...")
    candidate_rules, match_matrix, term_to_idx, tokenized = generate_rules(
        safe_inc, safe_exc, train_texts, train_labels, vectorizer,
        min_precision=min_rule_precision,
        min_support=min_rule_support,
        proximity_window=proximity_window,
    )
    print(f"  Candidate rules: {len(candidate_rules)}")
    if not candidate_rules:
        raise EmptyStageError("No rules met thresholds. Lower min_rule_precision or min_rule_support.")

    # Stage 4
    print(f"\n[Stage 4] Optimizing ruleset (mode={mode})...")
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        result = find_optimal_ruleset(
            candidate_rules, match_matrix, term_to_idx, tokenized, train_labels,
            mode=mode,
            target_precision=target_precision, target_recall=target_recall,
            min_precision=min_precision, min_recall=min_recall,
            max_rules=max_rules,
        )
    print(f"  Selected {result['n_rules']} rules. Train P={result['achieved_precision']}, R={result['achieved_recall']}")

    # Stage 5
    print("\n[Stage 5] Evaluating on test set...")
    test_match_matrix, _ = build_match_matrix(test_texts, vectorizer)
    test_tokenized = [tokenize(t) for t in test_texts]
    test_p, test_r, _ = evaluate_rule_combination_fast(
        result["selected_rules"], test_match_matrix, term_to_idx,
        test_tokenized, test_labels,
    )
    print(f"  Test P={test_p:.4f}, R={test_r:.4f}")
    result["test_precision"] = round(test_p, 4)
    result["test_recall"] = round(test_r, 4)

    # Stage 6
    print("\n[Stage 6] Exporting Snowflake regex...")
    inclusion_regex, exclusion_regex = export_snowflake_regex(
        result, chars_per_token=chars_per_token,
    )
    result["inclusion_regex"] = inclusion_regex
    result["exclusion_regex"] = exclusion_regex
    if inclusion_regex:
        regex_p, regex_r = validate_snowflake_regex(
            inclusion_regex, exclusion_regex, test_texts, test_labels,
        )
        result["regex_test_precision"] = regex_p
        result["regex_test_recall"] = regex_r
        print(f"  Regex test P={regex_p}, R={regex_r}")

    dollar_sql, quoted_sql = emit_snowflake_sql(
        inclusion_regex, exclusion_regex, table=table_name, text_col=text_col,
    )

    # Save
    output = {
        "mode": mode,
        "train_precision": result["achieved_precision"],
        "train_recall": result["achieved_recall"],
        "test_precision": result["test_precision"],
        "test_recall": result["test_recall"],
        "regex_test_precision": result.get("regex_test_precision"),
        "regex_test_recall": result.get("regex_test_recall"),
        "inclusion_keywords": result["inclusion_keywords"],
        "exclusion_keywords": result["exclusion_keywords"],
        "inclusion_regex": inclusion_regex,
        "exclusion_regex": exclusion_regex,
        "snowflake_sql_dollar_quoted": dollar_sql,
        "snowflake_sql_single_quoted": quoted_sql,
        "rules": [r.to_dict() for r in result["selected_rules"]],
        "frontier": result.get("frontier"),
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to: {output_path}")
    return result


def plot_frontier(result):
    """Plot the precision-recall frontier with the selected point highlighted."""
    if "frontier" not in result or not result["frontier"]:
        print("No frontier data to plot (run with mode='frontier').")
        return
    frontier = result["frontier"]
    precisions = [p["achieved_precision"] for p in frontier]
    recalls = [p["achieved_recall"] for p in frontier]
    floors = [p["precision_floor"] for p in frontier]

    plt.figure(figsize=(9, 6))
    plt.plot(recalls, precisions, "o-", color="steelblue", linewidth=2, markersize=8)
    for r, p, f in zip(recalls, precisions, floors):
        plt.annotate(
            f"floor={f}\n({p:.2f}, {r:.2f})",
            (r, p), textcoords="offset points", xytext=(8, 6), fontsize=8,
        )
    sel_p = result["achieved_precision"]
    sel_r = result["achieved_recall"]
    plt.scatter([sel_r], [sel_p], color="crimson", s=200, zorder=5,
                label=f"Selected: P={sel_p:.3f}, R={sel_r:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Frontier")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left")
    plt.xlim(0, 1.02)
    plt.ylim(0, 1.02)
    plt.tight_layout()
    plt.show()


# =============================================================================
# NOTEBOOK ENTRY POINT
# =============================================================================
# For interactive cell-by-cell use, copy the configuration below into a
# notebook cell, then paste each stage from the conversation into separate
# cells. This block runs the full pipeline end-to-end as a script.

if __name__ == "__main__":
    INPUT_CSV = "labeled_data.csv"
    TEXT_COL = "text"
    LABEL_COL = "is_swiftpay"
    MODE = "frontier"  # "targets" | "maximize_precision" | "maximize_recall" | "frontier"

    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} rows from {INPUT_CSV}")
    print(f"Class distribution:\n{df[LABEL_COL].value_counts()}\n")

    try:
        result = run_pipeline(
            df,
            text_col=TEXT_COL,
            label_col=LABEL_COL,
            mode=MODE,
            target_precision=0.90,
            target_recall=0.75,
            min_precision=0.85,
            min_recall=0.70,
            test_size=0.3,
            max_rules=15,
            output_path="sieve_rules.json",
        )
        print("\n" + "=" * 70)
        print("PIPELINE COMPLETE")
        print("=" * 70)
        if MODE == "frontier":
            plot_frontier(result)
    except (TargetNotAchievableError, EmptyStageError) as e:
        print(f"\nPipeline failed: {e}")
