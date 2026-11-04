"""
=============================================================
FRAUD DETECTION PIPELINE — Part 2
Anomaly Detection & Machine Learning
=============================================================

Reads outputs from Part 1:
  - graph_metrics.csv
  - preprocessed_transactions.csv

Builds 3 detection layers:
  Layer 1 — Rule-based flags (fast, interpretable)
  Layer 2 — Isolation Forest anomaly detection (unsupervised)
  Layer 3 — Random Forest classifier (supervised, best accuracy)

Then combines them into a final risk score.
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, average_precision_score, roc_curve
)
from sklearn.pipeline import Pipeline
import warnings
import json
import os
import joblib
import mlflow
import mlflow.sklearn

# Label-derived columns from Part 1 — never allowed as model inputs.
# (orig_/dest_ prefixed versions are created by the merge below.)
LABEL_COLUMNS = ['fraud_tx_count', 'is_known_fraud']
LEAKY = {f"{p}{c}" for p in ("orig_", "dest_") for c in LABEL_COLUMNS} | {'isFlaggedFraud'}

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── MLflow experiment setup ───────────────────────────────────
# Tracks every model run: parameters, metrics, artifacts
# Launch the UI: mlflow ui  →  open http://localhost:5000
mlflow.set_experiment("fraud-detection-pipeline")


# ─────────────────────────────────────────────────────────────
# STEP 1 — Load & Merge Features
# ─────────────────────────────────────────────────────────────

def load_and_merge():
    """
    Merges transaction-level features (from preprocessing)
    with node-level graph metrics (from graph construction).

    This is the key insight: we're giving the ML model both
    LOCAL features (this specific transaction) and
    GLOBAL features (how this account behaves across all transactions).
    """
    print("Loading preprocessed data and graph metrics...")

    try:
        df = pd.read_csv("preprocessed_transactions.csv")
        metrics = pd.read_csv("graph_metrics.csv")
    except FileNotFoundError:
        print("ERROR: Run 01_data_and_graph.py first to generate the input files.")
        raise

    print(f"  Transactions: {len(df):,}")
    print(f"  Node metrics: {len(metrics):,}")

    # Merge sender's graph metrics onto each transaction
    sender_metrics = metrics.add_prefix('orig_').rename(columns={'orig_node': 'nameOrig'})
    dest_metrics   = metrics.add_prefix('dest_').rename(columns={'dest_node': 'nameDest'})

    df = df.merge(sender_metrics, on='nameOrig', how='left')
    df = df.merge(dest_metrics,   on='nameDest',  how='left')

    # Fill missing (nodes with no outgoing/incoming transactions)
    graph_cols = [c for c in df.columns if c.startswith(('orig_', 'dest_'))]
    df[graph_cols] = df[graph_cols].fillna(0)

    print(f"  Merged dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────────────────────────
# STEP 2 — Feature Matrix
# ─────────────────────────────────────────────────────────────

def build_feature_matrix(df):
    """
    Selects and organizes features into 4 groups:

    Group 1 — Transaction features (this specific transaction)
    Group 2 — Sender graph features (how the sender behaves overall)
    Group 3 — Receiver graph features (how the receiver behaves)
    Group 4 — Interaction features (relationship between sender & receiver)
    """
    print("\nBuilding feature matrix...")

    # ── Group 1: Transaction-level features ──
    transaction_features = [
        'log_amount',           # Log of transaction amount
        'amount_ratio',         # Fraction of balance sent
        'balance_drain',        # Sender drained to zero?
        'is_round_amount',      # Suspicious round number?
        'dest_is_customer',     # Sending to customer account?
        'has_balance_error',    # Balance arithmetic doesn't add up?
        'error_orig',           # Magnitude of sender balance error
        'error_dest',           # Magnitude of receiver balance error
    ]

    # ── Group 2: Sender graph features ──
    sender_features = [
        'orig_in_degree_cent',      # How many people send TO this sender?
        'orig_out_degree_cent',     # How many people this sender sends TO
        'orig_betweenness',         # Is sender a bridge between communities?
        'orig_pagerank',            # Sender's overall network influence
        'orig_clustering',          # Are sender's connections interconnected?
        'orig_balance_drains',      # How many times sender drained balance?
        # NOTE: orig_fraud_tx_count was removed — it is computed from isFraud,
        # so it hands the model the answer (that is why AUC was 1.000).
    ]

    # ── Group 3: Receiver graph features ──
    receiver_features = [
        'dest_in_degree_cent',      # Receiver is a popular destination?
        'dest_out_degree_cent',     # Receiver then sends to many others?
        'dest_betweenness',         # Receiver bridges communities?
        'dest_pagerank',            # Receiver's overall influence
        'dest_clustering',          # Receiver's neighborhood density
        # dest_fraud_tx_count removed for the same reason (label leakage).
    ]

    # ── Combine all features ──
    all_features = transaction_features + sender_features + receiver_features
    available = [f for f in all_features if f in df.columns]
    missing   = [f for f in all_features if f not in df.columns]

    if missing:
        print(f"  Warning: {len(missing)} features not found, skipping: {missing[:3]}...")

    leaked = [f for f in available if f in LEAKY]
    assert not leaked, f"Label-derived features must not be used: {leaked}"

    X = df[available].copy()
    y = df['isFraud'].copy()

    # Handle any remaining NaN
    X = X.fillna(0)

    print(f"  Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} features")
    print(f"  Class balance: {y.sum()} fraud ({y.mean()*100:.1f}%) | {(y==0).sum()} legit")

    return X, y, available


def make_account_split(df, y, test_size=0.2, seed=42):
    """
    Train/test split grouped by sender account.

    A random row split puts the same account's transactions on both sides,
    so the model can memorise accounts instead of learning fraud patterns.
    Grouping by nameOrig keeps every sender wholly in train or wholly in test.
    We retry seeds until the test side has a reasonable share of fraud.
    """
    groups = df['nameOrig'].values
    for s in range(seed, seed + 50):
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=s)
        train_idx, test_idx = next(gss.split(df, y, groups))
        share = y.iloc[test_idx].sum() / max(y.sum(), 1)
        if 0.12 <= share <= 0.35:
            break
    print(f"\nAccount-grouped split: {len(train_idx):,} train rows / {len(test_idx):,} test rows")
    print(f"  Test fraud rows: {int(y.iloc[test_idx].sum())} "
          f"from {df.iloc[test_idx].loc[y.iloc[test_idx] == 1, 'nameOrig'].nunique()} sender accounts")
    return train_idx, test_idx, groups


# ─────────────────────────────────────────────────────────────
# STEP 3 — Layer 1: Rule-Based Detection
# ─────────────────────────────────────────────────────────────

def rule_based_detection(df):
    """
    Fast, interpretable rules based on domain knowledge.
    These run before any ML — they're instant and explainable.

    Rules based on real fraud patterns in PaySim and real banking:
    - Rule 1: Balance drain + large amount = high risk
    - Rule 2: Balance error = data manipulation
    - Rule 3: Round amount + drain to zero
    - Rule 4: Sender sits in an unusually tight cluster (ring-like)
    - Rule 5: Receiver is a high-betweenness customer account (mule-like)
    (Rules 4-5 used to check 'known fraud' counts — i.e. the label itself.)
    """
    print("\nLayer 1: Rule-based detection...")

    flags = pd.DataFrame(index=df.index)

    # Rule 1: Large amount that drains the sender's account
    flags['rule_drain_large'] = (
        (df['balance_drain'] == 1) &
        (df['amount'] > df['amount'].quantile(0.75))
    ).astype(int)

    # Rule 2: Balance arithmetic error (both sides)
    flags['rule_balance_error'] = df.get('has_balance_error', pd.Series(0, index=df.index))

    # Rule 3: Round number drain
    flags['rule_round_drain'] = (
        (df.get('is_round_amount', pd.Series(0, index=df.index)) == 1) &
        (df.get('balance_drain', pd.Series(0, index=df.index)) == 1)
    ).astype(int)

    # Rule 4: Sender's neighbours are unusually interconnected (ring-like)
    flags['rule_tight_cluster_sender'] = (
        df['orig_clustering'] > df['orig_clustering'].quantile(0.95)
    ).astype(int)

    # Rule 5: Receiver is a customer account acting as a money bridge
    flags['rule_bridge_recv'] = (
        (df['dest_betweenness'] > df['dest_betweenness'].quantile(0.9)) &
        (df['dest_is_customer'] == 1)
    ).astype(int)

    # Aggregate: any flag triggered?
    flags['rule_any_flag'] = (flags.sum(axis=1) > 0).astype(int)
    flags['rule_flag_count'] = flags.drop(columns='rule_any_flag').sum(axis=1)

    # Evaluate against known labels
    y_true = df['isFraud']
    y_pred = flags['rule_any_flag']

    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0

    print(f"  Rules triggered on {flags['rule_any_flag'].sum()} transactions")
    print(f"  Precision: {precision:.3f} | Recall: {recall:.3f}")
    print(f"  True Positives: {tp} | False Positives: {fp} | Missed: {fn}")

    return flags


# ─────────────────────────────────────────────────────────────
# STEP 4 — Layer 2: Isolation Forest (Unsupervised Anomaly)
# ─────────────────────────────────────────────────────────────

def isolation_forest_detection(X, y, train_idx, test_idx):
    """
    Isolation Forest — detects anomalies WITHOUT needing labels.

    How it works:
    - Randomly splits features to 'isolate' data points
    - Anomalies (fraud) require fewer splits to isolate
      because they're in sparse, unusual regions of feature space
    - contamination=0.05 tells it to expect ~5% anomalies

    This is powerful because in the real world, you often don't
    have labeled fraud data — Isolation Forest finds suspicious
    transactions purely from their unusual feature values.
    """
    print("\nLayer 2: Isolation Forest anomaly detection...")

    # Standardize features (important for distance-based algorithms)
    # Fit scaler + model on TRAIN rows only, then score everything
    scaler = StandardScaler().fit(X.iloc[train_idx])
    X_scaled = scaler.transform(X)

    # Train the model
    # contamination = expected fraction of outliers (adjust based on your data)
    iso = IsolationForest(
        n_estimators=200,       # number of trees (more = more stable)
        contamination=0.05,     # expected fraud rate
        max_samples='auto',     # subsample size per tree
        random_state=42,
        n_jobs=-1               # use all CPU cores
    )

    # fit_predict returns: 1 = normal, -1 = anomaly
    iso.fit(X_scaled[train_idx])
    raw_pred = iso.predict(X_scaled)
    iso_pred = (raw_pred == -1).astype(int)  # convert to 0/1

    # Anomaly score: more negative = more anomalous
    iso_scores = -iso.score_samples(X_scaled)  # negate so higher = more suspicious

    # Evaluate on the held-out test accounts only
    yt, pt = y.values[test_idx], iso_pred[test_idx]
    tp = ((pt == 1) & (yt == 1)).sum()
    fp = ((pt == 1) & (yt == 0)).sum()
    fn = ((pt == 0) & (yt == 1)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0

    auc = roc_auc_score(yt, iso_scores[test_idx])
    ap = average_precision_score(yt, iso_scores[test_idx])
    print(f"  Test: flagged {pt.sum()} | Precision: {precision:.3f} | Recall: {recall:.3f}")
    print(f"  Test AUC-ROC: {auc:.3f} | AUC-PR: {ap:.3f}")

    return iso_pred, iso_scores, {"auc_roc": float(auc), "auc_pr": float(ap)}


# ─────────────────────────────────────────────────────────────
# STEP 5 — Layer 3: Random Forest (Supervised ML)
# ─────────────────────────────────────────────────────────────

def random_forest_detection(X, y, groups, train_idx, test_idx):
    """
    Random Forest classifier — best accuracy when you have labels.

    Why Random Forest works well for fraud:
    - Handles class imbalance well (with class_weight='balanced')
    - Naturally captures non-linear feature interactions
    - Gives feature importance — tells you WHY it flagged something
    - Robust to outliers (tree-based, not distance-based)
    - Fast to train and predict

    class_weight='balanced' compensates for the fact that fraud
    is rare — without it the model just predicts 'not fraud' for
    everything and gets 99% accuracy (useless).

    MLflow tracks every run — parameters, metrics, and the model
    artifact — so you can compare experiments and reproduce results.
    """
    print("\nLayer 3: Random Forest classifier...")

    # Split by SENDER ACCOUNT (see make_account_split): no account's
    # transactions appear in both train and test.
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print(f"  Train: {len(X_train):,} ({y_train.sum()} fraud)")
    print(f"  Test:  {len(X_test):,} ({y_test.sum()} fraud)")

    # RF hyperparameters — tracked by MLflow so you can compare runs
    rf_params = {
        "n_estimators":    200,
        "max_depth":       12,
        "min_samples_leaf": 5,
        "class_weight":    "balanced",
        "random_state":    42,
        "n_jobs":          -1,
    }

    # ── MLflow run ────────────────────────────────────────────
    # Everything inside this block is tracked automatically.
    # Run: mlflow ui → http://localhost:5000 to see all experiments
    with mlflow.start_run(run_name="random_forest_fraud_v1"):

        # 1. Log hyperparameters
        mlflow.log_params(rf_params)
        mlflow.log_param("train_size",    len(X_train))
        mlflow.log_param("test_size",     len(X_test))
        mlflow.log_param("n_features",    X.shape[1])
        mlflow.log_param("fraud_rate_train", float(y_train.mean().round(4)))
        mlflow.log_param("feature_names", list(X.columns))

        # 2. Train model
        rf = RandomForestClassifier(**rf_params)
        rf.fit(X_train, y_train)

        # 3. Predict
        y_prob = rf.predict_proba(X_test)[:, 1]
        y_pred = (y_prob > 0.5).astype(int)

        # 4. Compute metrics
        auc_roc    = roc_auc_score(y_test, y_prob)
        auc_pr     = average_precision_score(y_test, y_prob)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel() \
                         if len(np.unique(y_test)) > 1 else (0, 0, 0, 0)
        precision  = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall     = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1         = 2 * precision * recall / (precision + recall) \
                     if (precision + recall) > 0 else 0

        # 5. Log metrics to MLflow
        mlflow.log_metric("auc_roc",        auc_roc)
        mlflow.log_metric("auc_pr",         auc_pr)
        mlflow.log_metric("precision",      precision)
        mlflow.log_metric("recall",         recall)
        mlflow.log_metric("f1_score",       f1)
        mlflow.log_metric("true_positives", int(tp))
        mlflow.log_metric("false_positives",int(fp))
        mlflow.log_metric("false_negatives",int(fn))
        mlflow.log_metric("true_negatives", int(tn))

        # 6. Log feature importances as a CSV artifact
        importances = pd.DataFrame({
            "feature":    X.columns,
            "importance": rf.feature_importances_,
        }).sort_values("importance", ascending=False)
        importances.to_csv("feature_importances.csv", index=False)
        mlflow.log_artifact("feature_importances.csv")

        # 7. Log the trained model — can be loaded later with:
        #    model = mlflow.sklearn.load_model("runs:/<run_id>/model")
        # Newer MLflow (3.x) serialises sklearn models with skops and needs the
        # tree type marked as trusted; older MLflow uses artifact_path=.
        try:
            mlflow.sklearn.log_model(rf, name="model",
                                     skops_trusted_types=["sklearn.tree._tree.Tree"])
        except TypeError:
            mlflow.sklearn.log_model(rf, artifact_path="model")

        # 8. Log dataset info as tags
        mlflow.set_tags({
            "dataset":      os.environ.get("DATASET_TAG", "synthetic-paysim-like"),
            "split":        "grouped-by-sender-account",
            "model_type":   "RandomForestClassifier",
            "pipeline_step":"layer_3_supervised",
            "author":       "fraud-detection-pipeline",
        })

        print("\n  Classification Report (test set):")
        print(classification_report(y_test, y_pred,
                                    target_names=["Legit", "Fraud"]))
        print(f"  AUC-ROC : {auc_roc:.4f}")
        print(f"  AUC-PR  : {auc_pr:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        print("  Note: AUC-PR more informative than AUC-ROC for imbalanced data")
        print(f"\n  MLflow run logged — view at http://localhost:5000")
        print(f"  Run 'mlflow ui' in this folder to open the dashboard")

        print(f"\n  Top 10 most important features:")
        print(importances.head(10).to_string(index=False))

    # Scores for every row WITHOUT in-sample predictions:
    #   test rows  -> the model above (never saw these accounts)
    #   train rows -> out-of-fold predictions, folds grouped by account
    y_prob_full = np.zeros(len(X))
    y_prob_full[test_idx] = y_prob
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    y_prob_full[train_idx] = cross_val_predict(
        RandomForestClassifier(**rf_params), X_train, y_train,
        groups=groups[train_idx], cv=cv, method="predict_proba")[:, 1]

    metrics = {"auc_roc": float(auc_roc), "auc_pr": float(auc_pr),
               "precision@0.5": float(precision), "recall@0.5": float(recall),
               "f1@0.5": float(f1), "n_test": int(len(y_test)),
               "n_test_fraud": int(y_test.sum())}
    return rf, y_prob_full, importances, (X_test, y_test, y_prob), metrics


# ─────────────────────────────────────────────────────────────
# STEP 6 — Combine into Final Risk Score
# ─────────────────────────────────────────────────────────────

def compute_risk_score(df, rule_flags, iso_scores, rf_scores, test_idx):
    """
    Combines all 3 layers into a single interpretable risk score.

    Weights:
    - RF score contributes 60% (most accurate)
    - Isolation Forest 25% (catches novel patterns not in training data)
    - Rule flags 15% (fast, interpretable, always run)

    The final score is 0–100. Thresholds:
    - 0–30   = Low risk — auto-approve
    - 30–60  = Medium risk — enhanced monitoring
    - 60–80  = High risk — manual review queue
    - 80–100 = Critical — auto-block + alert
    """
    print("\nComputing final risk scores...")

    # Normalize Isolation Forest scores to 0–1
    iso_min, iso_max = iso_scores.min(), iso_scores.max()
    iso_norm = (iso_scores - iso_min) / (iso_max - iso_min + 1e-8)

    # Rule flag score: 0 = no flags, scales with number of flags
    rule_norm = (rule_flags['rule_flag_count'] / rule_flags['rule_flag_count'].max().clip(1)).values

    # Weighted combination
    risk_score = (
        0.60 * rf_scores +
        0.25 * iso_norm +
        0.15 * rule_norm
    ) * 100  # scale to 0–100

    # Risk tier
    def tier(score):
        if score >= 80: return "CRITICAL"
        if score >= 60: return "HIGH"
        if score >= 30: return "MEDIUM"
        return "LOW"

    results = df[['step', 'nameOrig', 'nameDest', 'amount', 'type', 'isFraud']].copy()
    results['rf_score']     = (rf_scores * 100).round(1)
    results['iso_score']    = (iso_norm * 100).round(1)
    results['rule_flags']   = rule_flags['rule_flag_count'].values
    results['risk_score']   = risk_score.round(1)
    results['risk_tier']    = [tier(s) for s in risk_score]
    results['split']        = 'train_oof'
    results.iloc[test_idx, results.columns.get_loc('split')] = 'test'

    print("\nRisk tier distribution:")
    print(results['risk_tier'].value_counts().to_string())

    print("\nRisk score by actual fraud label (test accounts):")
    print(results[results['split'] == 'test'].groupby('isFraud')['risk_score']
          .describe().round(2).to_string())

    # Sample high-risk transactions
    critical = results[results['risk_tier'] == 'CRITICAL'].head(10)
    if len(critical) > 0:
        print(f"\nTop CRITICAL transactions:")
        print(critical[['nameOrig', 'nameDest', 'amount', 'risk_score', 'isFraud']].to_string(index=False))

    return results


# ─────────────────────────────────────────────────────────────
# STEP 7 — Visualize Results
# ─────────────────────────────────────────────────────────────

def visualize_results(results, importances, eval_data):
    """
    4-panel visualization:
    - Top-left  : Risk score distribution (fraud vs. legit)
    - Top-right : Feature importance bar chart
    - Bottom-left : ROC curve
    - Bottom-right: Precision-Recall curve
    """
    print("\nGenerating results visualization...")

    X_test, y_test, y_prob = eval_data

    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor('#0a0e17')
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    text_color   = '#94a3b8'
    grid_color   = '#1e2d40'
    fraud_color  = '#ef4444'
    legit_color  = '#3b82f6'
    accent_color = '#22c55e'

    ax_style = dict(facecolor='#0d1520')

    # ── 1. Risk Score Distribution ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set(**ax_style)
    ax1.set_title("Risk Score Distribution (test accounts)", color=text_color, fontsize=12, pad=8)

    test_rows = results[results['split'] == 'test']
    fraud_scores = test_rows[test_rows['isFraud'] == 1]['risk_score']
    legit_scores = test_rows[test_rows['isFraud'] == 0]['risk_score']

    bins = np.linspace(0, 100, 30)
    ax1.hist(legit_scores, bins=bins, alpha=0.7, color=legit_color,
             label=f'Legit (n={len(legit_scores)})', density=True)
    ax1.hist(fraud_scores, bins=bins, alpha=0.7, color=fraud_color,
             label=f'Fraud (n={len(fraud_scores)})', density=True)

    # Threshold lines
    for thresh, label, color in [(30, 'Med', '#f59e0b'), (60, 'High', '#f97316'), (80, 'Critical', '#ef4444')]:
        ax1.axvline(thresh, color=color, linestyle='--', linewidth=1, alpha=0.7)
        ax1.text(thresh + 1, ax1.get_ylim()[1] * 0.85, label, color=color, fontsize=7)

    ax1.legend(fontsize=8, facecolor='#0d1520', labelcolor=text_color, edgecolor=grid_color)
    ax1.set_xlabel("Risk Score (0–100)", color=text_color, fontsize=9)
    ax1.set_ylabel("Density", color=text_color, fontsize=9)
    ax1.tick_params(colors=text_color, labelsize=8)
    for spine in ax1.spines.values():
        spine.set_edgecolor(grid_color)
    ax1.grid(color=grid_color, linewidth=0.5, alpha=0.5)

    # ── 2. Feature Importance ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set(**ax_style)
    ax2.set_title("Top Feature Importances (Random Forest)", color=text_color, fontsize=12, pad=8)

    top_features = importances.head(12)
    colors = [accent_color if f.startswith(('orig_', 'dest_')) and f != 'dest_is_customer'
              else legit_color
              for f in top_features['feature']]

    bars = ax2.barh(range(len(top_features)), top_features['importance'],
                    color=colors, alpha=0.85, height=0.65)
    ax2.set_yticks(range(len(top_features)))
    ax2.set_yticklabels(top_features['feature'], fontsize=8, color=text_color)
    ax2.set_xlabel("Importance", color=text_color, fontsize=9)
    ax2.tick_params(colors=text_color, labelsize=8)
    ax2.invert_yaxis()
    for spine in ax2.spines.values():
        spine.set_edgecolor(grid_color)
    ax2.grid(axis='x', color=grid_color, linewidth=0.5, alpha=0.5)

    # Color legend
    legend_elements = [
        mpatches.Patch(color=accent_color, label='Account / graph features'),
        mpatches.Patch(color=legit_color, label='Transaction features'),
    ]
    ax2.legend(handles=legend_elements, fontsize=7, facecolor='#0d1520',
               labelcolor=text_color, edgecolor=grid_color, loc='lower right')

    # ── 3. ROC Curve ──
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set(**ax_style)
    ax3.set_title("ROC Curve", color=text_color, fontsize=12, pad=8)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_roc = roc_auc_score(y_test, y_prob)

    ax3.plot(fpr, tpr, color=accent_color, lw=2, label=f'AUC = {auc_roc:.3f}')
    ax3.plot([0, 1], [0, 1], color=grid_color, linestyle='--', lw=1, label='Random classifier')
    ax3.set_xlabel("False Positive Rate", color=text_color, fontsize=9)
    ax3.set_ylabel("True Positive Rate", color=text_color, fontsize=9)
    ax3.legend(fontsize=9, facecolor='#0d1520', labelcolor=text_color, edgecolor=grid_color)
    ax3.tick_params(colors=text_color, labelsize=8)
    for spine in ax3.spines.values():
        spine.set_edgecolor(grid_color)
    ax3.grid(color=grid_color, linewidth=0.5, alpha=0.5)

    # ── 4. Precision-Recall Curve ──
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set(**ax_style)
    ax4.set_title("Precision-Recall Curve", color=text_color, fontsize=12, pad=8)

    precision_vals, recall_vals, thresholds = precision_recall_curve(y_test, y_prob)
    avg_precision = average_precision_score(y_test, y_prob)
    baseline = y_test.mean()

    ax4.plot(recall_vals, precision_vals, color='#a78bfa', lw=2,
             label=f'AP = {avg_precision:.3f}')
    ax4.axhline(baseline, color=grid_color, linestyle='--', lw=1,
                label=f'Baseline ({baseline:.3f})')

    # Mark common threshold points
    for target_recall in [0.8, 0.9]:
        idx = np.argmin(np.abs(recall_vals - target_recall))
        if idx < len(thresholds):
            ax4.scatter(recall_vals[idx], precision_vals[idx],
                       color=fraud_color, s=50, zorder=5)
            ax4.annotate(f'R={target_recall:.0%}\nP={precision_vals[idx]:.2f}',
                        (recall_vals[idx], precision_vals[idx]),
                        textcoords="offset points", xytext=(8, -12),
                        fontsize=7, color=text_color)

    ax4.set_xlabel("Recall", color=text_color, fontsize=9)
    ax4.set_ylabel("Precision", color=text_color, fontsize=9)
    ax4.set_xlim([0, 1]); ax4.set_ylim([0, 1.05])
    ax4.legend(fontsize=9, facecolor='#0d1520', labelcolor=text_color, edgecolor=grid_color)
    ax4.tick_params(colors=text_color, labelsize=8)
    for spine in ax4.spines.values():
        spine.set_edgecolor(grid_color)
    ax4.grid(color=grid_color, linewidth=0.5, alpha=0.5)
    ax4.text(0.5, 0.05,
             "Precision-Recall is more meaningful than ROC for imbalanced data",
             ha='center', color='#334155', fontsize=7, transform=ax4.transAxes)

    plt.savefig('fraud_model_results.png', dpi=150,
                bbox_inches='tight', facecolor='#0a0e17')
    print("  Saved: fraud_model_results.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Load merged features
    df = load_and_merge()

    # 2. Build feature matrix
    X, y, feature_names = build_feature_matrix(df)

    # 3. Account-grouped train/test split (shared by every layer)
    train_idx, test_idx, groups = make_account_split(df, y)

    # 4. Layer 1: Rule-based (no training — evaluated on all rows)
    rule_flags = rule_based_detection(df)

    # 5. Layer 2: Isolation Forest (fit on train accounts)
    iso_pred, iso_scores, iso_metrics = isolation_forest_detection(X, y, train_idx, test_idx)

    # 6. Layer 3: Random Forest
    rf_model, rf_scores, importances, eval_data, rf_metrics = random_forest_detection(
        X, y, groups, train_idx, test_idx)

    # 7. Combine into risk score
    results = compute_risk_score(df, rule_flags, iso_scores, rf_scores, test_idx)
    combo_auc = roc_auc_score(y.iloc[test_idx], results['risk_score'].iloc[test_idx])
    combo_ap = average_precision_score(y.iloc[test_idx], results['risk_score'].iloc[test_idx])

    # Save model + features so Part 3 can run SHAP
    joblib.dump({"model": rf_model, "features": feature_names}, "rf_model.joblib")
    os.makedirs("results", exist_ok=True)
    with open("results/part2_metrics.json", "w") as f:
        json.dump({
            "split": "grouped by sender account, 80/20",
            "fraud_rate_test": float(y.iloc[test_idx].mean()),
            "isolation_forest": iso_metrics,
            "random_forest": rf_metrics,
            "combined_risk_score": {"auc_roc": float(combo_auc), "auc_pr": float(combo_ap)},
        }, f, indent=2)
    print("\nSaved: rf_model.joblib, results/part2_metrics.json")

    # 8. Visualize
    visualize_results(results, importances, eval_data)

    # Save final results
    results.to_csv("fraud_risk_scores.csv", index=False)
    print("\nSaved: fraud_risk_scores.csv")
    print("Run 03_explainability.py next →")
