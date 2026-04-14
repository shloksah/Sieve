"""
Sieve — Stage 3: Rule generation and evaluation.

Generates boolean and proximity keyword rules from safe inclusion/exclusion
terms, evaluates them using vectorized sparse matrix operations.
"""

import numpy as np
from dataclasses import dataclass, asdict, field
from typing import Optional

from utils import tokenize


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
