"""
Sieve — Stage 2: Co-occurrence safety check.

Prunes inclusion/exclusion term pairs that collide too often,
preventing exclusion terms from nuking real positives.
"""

import numpy as np
import pandas as pd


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
