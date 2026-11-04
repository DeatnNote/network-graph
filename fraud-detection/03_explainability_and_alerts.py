"""
=============================================================
FRAUD DETECTION PIPELINE — Part 3
Explainability, Alert System & Production Summary
=============================================================

Reads outputs from Part 2:
  - fraud_risk_scores.csv
  - preprocessed_transactions.csv

Covers:
  - SHAP explainability (WHY was this flagged?)
  - Alert report generator
  - Threshold tuning (precision vs. recall tradeoff)
  - Production deployment checklist
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings

warnings.filterwarnings("ignore")
np.random.seed(42)


# ─────────────────────────────────────────────────────────────
# STEP 1 — SHAP Explainability
# ─────────────────────────────────────────────────────────────

def explain_with_shap(rf_model, X, feature_names, n_samples=200):
    """
    SHAP (SHapley Additive exPlanations) answers:
    "WHY did the model flag this specific transaction?"

    For each prediction it gives a contribution score per feature:
    - Positive SHAP value = pushed score TOWARD fraud
    - Negative SHAP value = pushed score AWAY from fraud
    - Magnitude = how strong the influence was

    Example output for one transaction:
      balance_drain       +0.34  ← biggest reason it was flagged
      orig_betweenness    +0.18  ← sender is a network bridge
      log_amount          +0.12  ← unusually large amount
      dest_is_customer    +0.09  ← sending to customer, not merchant
      orig_clustering     -0.05  ← sender's cluster looks normal (negative)

    This is CRITICAL for real deployments — fraud analysts need
    to understand WHY an alert fired, not just that it fired.
    """
    try:
        import shap
        print("\nComputing SHAP values...")

        # TreeExplainer is the fast version for tree-based models
        explainer = shap.TreeExplainer(rf_model)

        # Sample for speed (SHAP can be slow on large datasets)
        sample_idx = np.random.choice(len(X), min(n_samples, len(X)), replace=False)
        X_sample = X.iloc[sample_idx]

        shap_values = explainer.shap_values(X_sample)

        # Older SHAP: list [class_0, class_1]; newer SHAP: array (n, features, 2).
        # Either way we want the fraud class (index 1).
        if isinstance(shap_values, list):
            shap_fraud = shap_values[1]
        elif np.ndim(shap_values) == 3:
            shap_fraud = shap_values[:, :, 1]
        else:
            shap_fraud = shap_values

        # Summary plot — overall feature importance by SHAP
        plt.figure(figsize=(10, 6))
        plt.gca().set_facecolor('#0d1520')
        plt.gcf().set_facecolor('#0a0e17')
        shap.summary_plot(shap_fraud, X_sample, feature_names=feature_names,
                         show=False, color_bar=True)
        plt.title("SHAP Feature Importance — Fraud Detection", color='#94a3b8', fontsize=12)
        plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight', facecolor='#0a0e17')
        print("  Saved: shap_summary.png")
        plt.show()

        return explainer, shap_fraud, sample_idx

    except ImportError:
        print("\nSHAP not installed. Run: pip install shap")
        print("Skipping explainability step...")
        return None, None, None


def explain_single_transaction(explainer, X, shap_fraud, idx, feature_names):
    """
    Explains a single transaction decision in human-readable form.
    This is what a fraud analyst would see in their dashboard.
    """
    if explainer is None:
        return

    shap_vals = shap_fraud[idx]
    contributions = pd.DataFrame({
        'feature': feature_names,
        'shap_value': shap_vals,
        'feature_value': X.iloc[idx].values
    }).sort_values('shap_value', key=abs, ascending=False)

    print("\n" + "="*55)
    print("TRANSACTION EXPLANATION REPORT")
    print("="*55)
    print(f"\nTop factors pushing toward FRAUD (+) or away (-):\n")

    for _, row in contributions.head(8).iterrows():
        direction = "→ FRAUD" if row['shap_value'] > 0 else "→ LEGIT"
        bar_len = int(abs(row['shap_value']) * 30)
        bar = "█" * bar_len
        print(f"  {row['feature']:<30} {row['shap_value']:+.3f}  {bar} {direction}")

    print(f"\n  Feature values for this transaction:")
    for _, row in contributions.head(8).iterrows():
        print(f"    {row['feature']:<30} = {row['feature_value']:.4f}")


# ─────────────────────────────────────────────────────────────
# STEP 2 — Threshold Tuning
# ─────────────────────────────────────────────────────────────

def tune_threshold(results):
    """
    The decision threshold (default 0.5) is a business decision,
    not a model parameter.

    Tradeoff:
    - Lower threshold → catch more fraud (higher recall)
      BUT more false alarms (lower precision)
    - Higher threshold → fewer false alarms
      BUT miss more real fraud

    Different business contexts need different balances:
    - Retail bank: high recall (don't miss fraud, customer pays)
    - Investment: high precision (don't block legit transactions)
    - Wire transfer: block everything suspicious (irreversible)
    """
    print("\nThreshold analysis...")
    print("="*55)
    print(f"{'Threshold':>10} {'Flagged':>10} {'True Fraud':>12} {'False Alarm':>12} {'Missed':>8} {'Precision':>10} {'Recall':>8}")
    print("-"*70)

    # Thresholds are judged on held-out test accounts only
    if 'split' in results.columns:
        results = results[results['split'] == 'test']
        print("(test accounts only)")
    y_true = results['isFraud']
    y_score = results['risk_score'] / 100  # normalize back to 0–1

    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    for thresh in thresholds:
        y_pred = (y_score >= thresh).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        flagged   = y_pred.sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0

        marker = " ◄ recommended" if thresh == 0.5 else ""
        print(f"  {thresh:>8.1f}   {flagged:>8,}   {tp:>10,}   {fp:>10,}   {fn:>6,}   {precision:>8.3f}   {recall:>6.3f}{marker}")

    print("\nInterpretation guide:")
    print("  Precision = of all flagged, what % were real fraud")
    print("  Recall    = of all real fraud, what % did we catch")
    print("  Missed    = real fraud transactions we didn't catch")


# ─────────────────────────────────────────────────────────────
# STEP 3 — Alert Report Generator
# ─────────────────────────────────────────────────────────────

def generate_alert_report(results, top_n=20):
    """
    Generates the kind of alert report a fraud analyst would
    receive in a real banking system.

    In production, this would:
    - Send to a case management system (e.g. Actimize, NICE)
    - Trigger email/SMS alerts for CRITICAL tier
    - Auto-block CRITICAL transactions above a certain amount
    - Queue HIGH tier for analyst review within 4 hours
    """
    print("\n" + "="*55)
    print("FRAUD ALERT REPORT")
    print("="*55)

    # Summary stats
    total = len(results)
    critical = (results['risk_tier'] == 'CRITICAL').sum()
    high     = (results['risk_tier'] == 'HIGH').sum()
    medium   = (results['risk_tier'] == 'MEDIUM').sum()
    low      = (results['risk_tier'] == 'LOW').sum()

    true_fraud = results['isFraud'].sum()
    detected   = results[(results['risk_tier'].isin(['CRITICAL', 'HIGH'])) & (results['isFraud'] == 1)].shape[0]
    detection_rate = detected / true_fraud if true_fraud > 0 else 0

    print(f"\n  Total transactions analyzed : {total:,}")
    print(f"  ┌─ CRITICAL (auto-block)    : {critical:,}")
    print(f"  ├─ HIGH (manual review)     : {high:,}")
    print(f"  ├─ MEDIUM (monitor)         : {medium:,}")
    print(f"  └─ LOW (auto-approve)       : {low:,}")
    print(f"\n  Known fraud in dataset      : {true_fraud:,}")
    print(f"  Fraud caught (CRIT+HIGH)    : {detected:,} ({detection_rate*100:.1f}%)")

    # Top CRITICAL alerts
    critical_alerts = results[results['risk_tier'] == 'CRITICAL'].nlargest(top_n, 'risk_score')

    if len(critical_alerts) > 0:
        print(f"\n  TOP {min(top_n, len(critical_alerts))} CRITICAL ALERTS:")
        print(f"  {'#':<4} {'Sender':<15} {'Receiver':<15} {'Amount':>12} {'Risk':>6} {'Actual Fraud':>13}")
        print("  " + "-"*68)

        for i, (_, row) in enumerate(critical_alerts.iterrows(), 1):
            fraud_marker = "  ✓ CONFIRMED" if row['isFraud'] == 1 else "  ? Unconfirmed"
            print(f"  {i:<4} {row['nameOrig'][:14]:<15} {row['nameDest'][:14]:<15} "
                  f"${row['amount']:>11,.0f}  {row['risk_score']:>5.1f} {fraud_marker}")

    # Top suspicious accounts (by total risk exposure)
    account_risk = results[results['risk_tier'].isin(['CRITICAL', 'HIGH'])].groupby('nameOrig').agg(
        alerts=('risk_score', 'count'),
        max_risk=('risk_score', 'max'),
        total_amount=('amount', 'sum'),
        confirmed_fraud=('isFraud', 'sum')
    ).sort_values('max_risk', ascending=False)

    if len(account_risk) > 0:
        print(f"\n  TOP SUSPICIOUS ACCOUNTS:")
        print(f"  {'Account':<15} {'Alerts':>7} {'Max Risk':>9} {'Total Amount':>14} {'Confirmed':>10}")
        print("  " + "-"*58)
        for acc, row in account_risk.head(10).iterrows():
            print(f"  {acc[:14]:<15} {row['alerts']:>7} {row['max_risk']:>8.1f}  ${row['total_amount']:>12,.0f} {row['confirmed_fraud']:>9}")

    return critical_alerts


# ─────────────────────────────────────────────────────────────
# STEP 4 — Visualize Risk Score Dashboard
# ─────────────────────────────────────────────────────────────

def visualize_risk_dashboard(results):
    """
    Executive dashboard — what a fraud team lead would see
    at the start of each day.
    """
    print("\nGenerating risk dashboard...")

    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor('#0a0e17')
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    bg    = '#0d1520'
    grid  = '#1e2d40'
    text  = '#94a3b8'
    red   = '#ef4444'
    amber = '#f59e0b'
    green = '#22c55e'
    blue  = '#3b82f6'

    tier_colors = {'CRITICAL': red, 'HIGH': amber, 'MEDIUM': blue, 'LOW': green}

    # ── 1. Tier breakdown donut ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(bg)
    ax1.set_title("Risk Tier Breakdown", color=text, fontsize=11, pad=8)

    tier_counts = results['risk_tier'].value_counts()
    tiers = ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']
    counts = [tier_counts.get(t, 0) for t in tiers]
    colors = [tier_colors[t] for t in tiers]
    wedges, texts, autotexts = ax1.pie(
        counts, labels=tiers, colors=colors, autopct='%1.1f%%',
        startangle=90, pctdistance=0.75,
        wedgeprops={'edgecolor': '#0a0e17', 'linewidth': 2}
    )
    for t in texts: t.set_color(text); t.set_fontsize(9)
    for at in autotexts: at.set_color('#0a0e17'); at.set_fontsize(8); at.set_fontweight('bold')

    # ── 2. Amount at risk per tier ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(bg)
    ax2.set_title("Total Amount by Risk Tier ($)", color=text, fontsize=11, pad=8)

    amounts = [results[results['risk_tier'] == t]['amount'].sum() for t in tiers]
    bars = ax2.bar(tiers, [a/1e6 for a in amounts],
                   color=[tier_colors[t] for t in tiers], alpha=0.85, width=0.6)
    ax2.set_ylabel("Amount (millions)", color=text, fontsize=9)
    ax2.tick_params(colors=text, labelsize=8)
    for spine in ax2.spines.values(): spine.set_edgecolor(grid)
    ax2.grid(axis='y', color=grid, linewidth=0.5, alpha=0.5)
    for bar, amt in zip(bars, amounts):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'${amt/1e6:.1f}M', ha='center', va='bottom', color=text, fontsize=8)

    # ── 3. Hourly transaction volume + fraud flags ──
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(bg)
    ax3.set_title("Volume vs. Fraud Flags Over Time", color=text, fontsize=11, pad=8)

    if 'step' in results.columns:
        step_stats = results.groupby('step').agg(
            total=('amount', 'count'),
            flagged=('risk_tier', lambda x: (x.isin(['CRITICAL', 'HIGH'])).sum()),
            fraud=('isFraud', 'sum')
        ).reset_index()

        ax3.fill_between(step_stats['step'], step_stats['total'],
                        color=blue, alpha=0.2, label='All transactions')
        ax3.plot(step_stats['step'], step_stats['total'],
                color=blue, linewidth=1, alpha=0.7)
        ax3b = ax3.twinx()
        ax3b.plot(step_stats['step'], step_stats['flagged'],
                 color=amber, linewidth=1.5, label='High+ alerts', alpha=0.9)
        ax3b.tick_params(colors=text, labelsize=8)
        ax3b.set_facecolor(bg)
        for spine in ax3b.spines.values(): spine.set_edgecolor(grid)
        ax3b.set_ylabel("Alert count", color=amber, fontsize=9)

    ax3.set_xlabel("Time step (hour)", color=text, fontsize=9)
    ax3.set_ylabel("Transaction count", color=text, fontsize=9)
    ax3.tick_params(colors=text, labelsize=8)
    for spine in ax3.spines.values(): spine.set_edgecolor(grid)
    ax3.grid(color=grid, linewidth=0.5, alpha=0.5)

    # ── 4. Risk score heatmap by amount bucket ──
    ax4 = fig.add_subplot(gs[1, :2])
    ax4.set_facecolor(bg)
    ax4.set_title("Risk Score vs. Amount — Fraud Density Scatter", color=text, fontsize=11, pad=8)

    sample = results.sample(min(2000, len(results)))
    scatter_colors = [red if r == 1 else blue for r in sample['isFraud']]
    scatter_alpha  = [0.8 if r == 1 else 0.15 for r in sample['isFraud']]

    ax4.scatter(np.log1p(sample['amount']), sample['risk_score'],
               c=scatter_colors, alpha=scatter_alpha, s=15)

    ax4.axhline(80, color=red,   linestyle='--', linewidth=1, alpha=0.6, label='Critical (80)')
    ax4.axhline(60, color=amber, linestyle='--', linewidth=1, alpha=0.6, label='High (60)')
    ax4.axhline(30, color=blue,  linestyle='--', linewidth=1, alpha=0.4, label='Medium (30)')

    ax4.set_xlabel("log(Amount)", color=text, fontsize=9)
    ax4.set_ylabel("Risk Score", color=text, fontsize=9)
    ax4.legend(fontsize=8, facecolor=bg, labelcolor=text, edgecolor=grid)
    ax4.tick_params(colors=text, labelsize=8)
    for spine in ax4.spines.values(): spine.set_edgecolor(grid)
    ax4.grid(color=grid, linewidth=0.5, alpha=0.4)

    # ── 5. Confusion summary ──
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor(bg)
    ax5.set_title("Detection Summary", color=text, fontsize=11, pad=8)
    ax5.axis('off')

    # Confusion summary on held-out test accounts only
    ev = results[results['split'] == 'test'] if 'split' in results.columns else results
    ax5.set_title("Detection Summary (test accounts)", color=text, fontsize=11, pad=8)
    flagged    = ev['risk_tier'].isin(['CRITICAL', 'HIGH'])
    true_fraud = ev['isFraud'] == 1
    tp = (flagged & true_fraud).sum()
    fp = (flagged & ~true_fraud).sum()
    fn = (~flagged & true_fraud).sum()
    tn = (~flagged & ~true_fraud).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    summary_lines = [
        ("True Positives (caught fraud)",     f"{tp:,}",   green),
        ("False Positives (false alarms)",    f"{fp:,}",   amber),
        ("False Negatives (missed fraud)",    f"{fn:,}",   red),
        ("True Negatives (correct approve)",  f"{tn:,}",   blue),
        ("", "", text),
        ("Precision",  f"{precision:.3f}", green if precision > 0.7 else amber),
        ("Recall",     f"{recall:.3f}",    green if recall > 0.7 else amber),
        ("F1 Score",   f"{f1:.3f}",        green if f1 > 0.7 else amber),
    ]

    y_pos = 0.95
    for label, value, color in summary_lines:
        if not label:
            y_pos -= 0.08
            continue
        ax5.text(0.05, y_pos, label, color=text, fontsize=9, transform=ax5.transAxes)
        ax5.text(0.72, y_pos, value, color=color, fontsize=9,
                fontweight='bold', transform=ax5.transAxes)
        y_pos -= 0.1

    plt.savefig('fraud_risk_dashboard.png', dpi=150,
                bbox_inches='tight', facecolor='#0a0e17')
    print("  Saved: fraud_risk_dashboard.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# STEP 5 — Production Checklist
# ─────────────────────────────────────────────────────────────

def print_production_checklist():
    """
    Everything you need to take this from a script to a
    real production fraud detection system.
    """
    print("\n" + "="*60)
    print("PRODUCTION DEPLOYMENT CHECKLIST")
    print("="*60)

    sections = {
        "Data Pipeline": [
            "Replace CSV loading with real-time Kafka stream consumer",
            "Add schema validation (Great Expectations or Pydantic)",
            "Set up feature store (Feast or Tecton) for serving graph metrics",
            "Implement incremental graph updates (don't rebuild full graph each time)",
            "Add data drift monitoring (evidently AI or Whylogs)",
        ],
        "Model": [
            "Retrain weekly on new labeled fraud data",
            "A/B test new model versions before full rollout",
            "Monitor model performance metrics daily (AUC, precision, recall)",
            "Set up alerts if AUC drops > 5% week-over-week",
            "Add XGBoost or LightGBM as alternative to Random Forest",
            "Consider Graph Neural Networks (PyTorch Geometric) for richer embeddings",
        ],
        "Explainability": [
            "Integrate SHAP into every alert (required for GDPR Article 22)",
            "Build analyst-facing explanation UI (reason codes per alert)",
            "Log all model decisions with feature values for audit trail",
            "Generate monthly explainability reports for compliance",
        ],
        "Infrastructure": [
            "Containerize with Docker (Dockerfile included below)",
            "Deploy on Kubernetes for horizontal scaling",
            "Add Redis cache for graph metric lookups (sub-millisecond latency)",
            "Set latency SLA: < 200ms per transaction scoring",
            "Build REST API endpoint: POST /score-transaction",
        ],
        "Compliance & Ethics": [
            "Bias audit: check false positive rates across demographic groups",
            "Implement human review for all auto-blocked accounts",
            "Right-to-explanation process for blocked customers (GDPR/CCPA)",
            "Quarterly model fairness report",
            "Maintain model card documentation",
        ],
    }

    for section, items in sections.items():
        print(f"\n  {section}:")
        for item in items:
            print(f"    □ {item}")

    print("\n" + "="*60)
    print("USEFUL NEXT STEPS FOR YOUR PORTFOLIO")
    print("="*60)
    print("""
  1. Download the real PaySim dataset from Kaggle
     → Run this pipeline on 6M real transactions

  2. Add a Graph Neural Network layer
     → pip install torch-geometric
     → Replace RandomForest with GraphSAGE or GCN
     → This is state-of-the-art for fraud detection

  3. Build a real-time scoring API
     → FastAPI + uvicorn
     → POST /score with transaction JSON → returns risk_score + reasons

  4. Add temporal features
     → "This account's transaction frequency tripled in the last hour"
     → Velocity checks are among the strongest fraud signals

  5. Deploy a Streamlit dashboard
     → pip install streamlit
     → Upload a CSV → see fraud scores + graph visualization
     → Host free on Streamlit Cloud
    """)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Load results from Part 2
    try:
        results = pd.read_csv("fraud_risk_scores.csv")
        df      = pd.read_csv("preprocessed_transactions.csv")
        print(f"Loaded {len(results):,} scored transactions")
    except FileNotFoundError:
        print("ERROR: Run 02_anomaly_and_ml.py first.")
        raise

    # 1. SHAP explanations for the Part 2 Random Forest
    try:
        import joblib
        bundle = joblib.load("rf_model.joblib")
        sender = pd.read_csv("graph_metrics.csv").add_prefix('orig_').rename(columns={'orig_node': 'nameOrig'})
        receiver = pd.read_csv("graph_metrics.csv").add_prefix('dest_').rename(columns={'dest_node': 'nameDest'})
        X_all = (df.merge(sender, on='nameOrig', how='left')
                   .merge(receiver, on='nameDest', how='left'))[bundle["features"]].fillna(0)
        test_rows = np.where(results['split'] == 'test')[0] if 'split' in results.columns else np.arange(len(X_all))
        X_test = X_all.iloc[test_rows].reset_index(drop=True)
        explainer, shap_fraud, sample_idx = explain_with_shap(bundle["model"], X_test, bundle["features"])
        if explainer is not None:
            # Explain the highest-scoring sampled transaction
            sampled_scores = results.iloc[test_rows].iloc[sample_idx]['risk_score'].values
            k = int(np.argmax(sampled_scores))
            explain_single_transaction(explainer, X_test.iloc[sample_idx].reset_index(drop=True),
                                       shap_fraud, k, bundle["features"])
    except FileNotFoundError:
        print("rf_model.joblib not found — re-run 02_anomaly_and_ml.py to enable SHAP.")

    # 2. Threshold analysis
    tune_threshold(results)

    # 3. Alert report
    critical_alerts = generate_alert_report(results)

    # 4. Risk dashboard
    visualize_risk_dashboard(results)

    # 5. Production checklist
    print_production_checklist()

    print("\n" + "="*55)
    print("PIPELINE COMPLETE")
    print("="*55)
    print("  Output files:")
    print("    fraud_graph_visualization.png  (Part 1)")
    print("    graph_metrics.csv              (Part 1)")
    print("    fraud_model_results.png        (Part 2)")
    print("    fraud_risk_scores.csv          (Part 2)")
    print("    fraud_risk_dashboard.png       (Part 3)")
