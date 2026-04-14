"""
Sieve — Stage 6: Snowflake POSIX regex export.

Converts selected rules into POSIX ERE regex patterns compatible with
Snowflake's REGEXP_LIKE, with dollar-quoted and single-quoted SQL variants.
"""

import re

import numpy as np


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
