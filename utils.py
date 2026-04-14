"""
Sieve — Shared utilities, exceptions, and helpers.
"""

import re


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


def tokenize(text):
    """Tokenize text into lowercase word tokens."""
    return re.findall(r"\b\w+[\w\-]*\b", text.lower())
