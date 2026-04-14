"""
Sieve — Stage 1: Log-odds with informative Dirichlet prior.

Discovers discriminative terms between target and background text using
Monroe, Colaresi & Quinn (2008).
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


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
