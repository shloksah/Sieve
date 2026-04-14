"""
Sieve — End-to-end pipeline orchestrator.

Runs all six stages in sequence, or use individual stage modules
for cell-by-cell notebook exploration.

Usage:
    python pipeline.py
"""

import io
import json
import contextlib

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from utils import clean_input_data, EmptyStageError, TargetNotAchievableError
from logodds import log_odds_dirichlet, filter_useful_unigrams
from cooccurrence import check_cooccurrence, recommend_safe_keywords
from rules import generate_rules, build_match_matrix, tokenize
from optimization import find_optimal_ruleset, evaluate_rule_combination_fast
from export import export_snowflake_regex, validate_snowflake_regex, emit_snowflake_sql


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


if __name__ == "__main__":
    INPUT_CSV = "labeled_data.csv"
    TEXT_COL = "text"
    LABEL_COL = "is_swiftpay"
    MODE = "frontier"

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
