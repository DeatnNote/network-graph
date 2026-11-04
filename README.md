# Project 3 — Network Graph Analysis + Fraud Detection GNN

Graph-based fraud detection pipeline. Two parts: an interactive React force-directed graph explorer, and a 5-part Python ML pipeline that starts with classical graph metrics, upgrades to Graph Neural Networks (GCN, GraphSAGE, GAT), and benchmarks them on the real **Elliptic Bitcoin transaction graph** against no-graph baselines.

> **Leakage audit (v2).** The first version of this project reported AUC = 1.000 for every model. That was label leakage, not a great model — see [What was wrong with v1](#what-was-wrong-with-v1-and-what-changed). All numbers below come from the fixed pipeline.

---

## Why Graph-Based Fraud Detection

Standard ML treats each transaction in isolation. Graph ML sees the entire network of relationships — and fraud rings have very specific structural signatures invisible to row-based models.

```
Standard ML:
  Transaction: Alice → Bob, $50,000
  Features: [amount=50000, balance_drain=1, amount_ratio=0.98]
  → "Suspicious transaction"

Graph ML:
  Alice sits at the center of a tight 8-node cluster
  Every node in the cluster sent money to every other node within 6 hours
  The cluster has exactly 2 exit edges to external mule accounts
  → "Ring-like structure — worth an analyst's look"
```

---

## Pipeline Architecture

```
Raw Transactions (PaySim / real data)
        ↓
Part 1: Data & Graph
  ├── Feature engineering (balance drain, amount ratios, log transform)
  ├── NetworkX DiGraph construction
  ├── Graph metrics: PageRank · Betweenness · Clustering · Degree
  └── Community detection (Louvain algorithm)
        ↓
Part 2: ML Detection + MLflow Tracking
  ├── Layer 1: Rule-based flags   (instant, interpretable)
  ├── Layer 2: Isolation Forest   (unsupervised, no labels needed)
  ├── Layer 3: Random Forest      (supervised, best accuracy)
  ├── MLflow: logs params, metrics, feature importances, model
  └── Weighted risk score → 0–100 → LOW/MEDIUM/HIGH/CRITICAL
        ↓
Part 3: Explainability & Alerts
  ├── SHAP TreeExplainer (per-transaction reason codes)
  ├── Human-readable reason codes (the kind adverse-action / GDPR Art. 22 explanations rely on)
  ├── Threshold tuning (precision vs recall tradeoff)
  └── Executive risk dashboard
        ↓
Part 4: GNN Upgrade
  ├── NetworkX → PyTorch Geometric tensors
  ├── Three architectures: GCN · GraphSAGE · GAT
  ├── Same-feature baselines without the graph (LogReg, Random Forest)
  ├── 5 seeds · train/val/test split · early stopping on validation only
  ├── Enhanced risk score: RF(40%) + GNN(30%) + IF(20%) + Rules(10%)
  ├── t-SNE embedding visualization
  └── Temporal velocity features
        ↓
Part 5: Real-data benchmark (Elliptic Bitcoin graph)
  ├── ~203k transactions, ~234k edges, 49 time steps
  ├── Temporal split: train t1–29 · val t30–34 · test t35–49
  └── GCN / GraphSAGE / GAT vs. LogReg / Random Forest / MLP
```

---

## Results

### Synthetic data (Parts 1–4)

The generator in `01_data_and_graph.py` is synthetic, so these numbers show the pipeline works — they are **not** an estimate of real-world fraud performance. 1,568 accounts, 69 fraud accounts (6 rings + mules), ~5% fraud transactions.

**Transaction-level (Part 2, test = held-out sender accounts):**

| Model | AUC-ROC | AUC-PR | Precision@0.5 | Recall@0.5 |
|---|---|---|---|---|
| Isolation Forest (unsupervised) | 0.891 | 0.243 | — | — |
| Random Forest | 0.997 | 0.965 | 0.838 | 0.934 |

**Account-level (Part 4, mean ± std over 5 seeds, ~14 fraud accounts per test split):**

| Model | AUC-ROC | AUC-PR | F1@0.5 |
|---|---|---|---|
| Logistic Regression (no graph) | 0.967 ± 0.036 | 0.839 ± 0.053 | 0.582 ± 0.088 |
| Random Forest (no graph) | 0.985 ± 0.015 | 0.882 ± 0.071 | 0.794 ± 0.073 |
| GCN | 0.994 ± 0.006 | 0.928 ± 0.055 | 0.797 ± 0.063 |
| **GraphSAGE** | 0.987 ± 0.023 | **0.962 ± 0.039** | 0.767 ± 0.139 |
| GAT | 0.990 ± 0.008 | 0.941 ± 0.028 | 0.716 ± 0.052 |

On this data, message passing adds about +0.05–0.08 AUC-PR over a Random Forest that sees the same account features — but each test split has only 14 fraud accounts, so the error bars overlap. On real data (below) the ranking flips.

### Real data — Elliptic (Part 5)

~203k Bitcoin transactions, all 165 features. **Temporal split:** train on time steps 1–29, validate on 30–34, test on 35–49 (16,670 labelled test transactions, 1,083 illicit). Decision threshold chosen on validation. Mean ± std over 3 seeds.

| Model | AUC-PR | AUC-ROC | Illicit F1 | Precision | Recall |
|---|---|---|---|---|---|
| Logistic Regression (no graph) | 0.202 ± 0.000 | 0.848 ± 0.000 | 0.304 ± 0.000 | 0.188 ± 0.000 | 0.801 ± 0.000 |
| **Random Forest (no graph)** | **0.767 ± 0.002** | **0.890 ± 0.003** | **0.572 ± 0.162** | 0.524 ± 0.274 | 0.740 ± 0.023 |
| MLP (no graph) | 0.312 ± 0.018 | 0.858 ± 0.004 | 0.459 ± 0.022 | 0.351 ± 0.027 | 0.665 ± 0.017 |
| GCN | 0.452 ± 0.031 | 0.855 ± 0.010 | 0.497 ± 0.010 | 0.462 ± 0.048 | 0.549 ± 0.050 |
| GraphSAGE | 0.395 ± 0.045 | 0.853 ± 0.007 | 0.410 ± 0.028 | 0.294 ± 0.031 | 0.685 ± 0.017 |
| GAT | 0.541 ± 0.022 | 0.879 ± 0.011 | 0.455 ± 0.022 | 0.354 ± 0.036 | 0.647 ± 0.039 |

**What this shows**

- **A Random Forest beats every GNN** on real data (AUC-PR 0.767 vs. 0.541 for the best GNN, GAT). This matches the original Elliptic paper (Weber et al., 2019). Elliptic's features already include 72 neighbour-aggregated columns, so much of the graph signal is available to a tabular model.
- **Message passing still helps neural models:** GCN and GAT beat an MLP with the same features and depth (0.45–0.54 vs. 0.31 AUC-PR).
- **Synthetic results did not transfer.** GraphSAGE was the best model on synthetic data and the weakest GNN on Elliptic — the reason this benchmark exists.
- **Distribution shift:** Random Forest's F1 varies ±0.16 across seeds because the threshold is tuned on time steps 30–34 and illicit behaviour changes during the test period (a dark-market shutdown around step 43; see `elliptic_f1_by_timestep.png`). AUC-PR, which doesn't depend on a threshold, is the stable comparison.

**Next steps:** combine both (GNN embeddings as Random Forest features), try `--features local` to measure how much the pre-aggregated features carry, and add drift-aware threshold recalibration.

---

## What was wrong with v1 (and what changed)

| Problem in v1 | Effect | Fix in v2 |
|---|---|---|
| `fraud_tx_count` (count of an account's **labelled** fraud transactions) was a GNN node feature; `orig_/dest_fraud_tx_count` were Random Forest features | `fraud_tx_count > 0` is the definition of the label → AUC 1.000 | Removed; an `assert` now blocks label-derived columns |
| Rules 4–5 fired on "known fraud" counts | Rules were reading the label | Replaced with label-free structure rules (tight clusters, bridge accounts) |
| Synthetic fraud always drained the balance, always had a consistent destination balance, and was 10–100× larger than legit | Every single feature separated the classes | New generator: overlapping amounts, drains and bookkeeping errors in both classes, legit look-alike clusters, ring camouflage |
| Random row split | Same account in train and test | Part 2 splits by sender account |
| GNN early stopping watched the **test** set | Test labels chose the epoch | Separate validation split; test used once |
| Part 4 fallback generator built features as `metric + 0.3 × is_fraud` | Features were the label plus noise | Removed — Part 4 requires Part 1 outputs |
| Single split, single seed | 2–3 fraud nodes decided the score | 5 seeds, mean ± std |
| No baseline without the graph | No way to tell if message passing helped | LogReg / Random Forest / MLP on the same features |
| SHAP function was never called | `shap_summary.png` was never produced | Wired into Part 3; handles the newer SHAP output shape |
| Part 4 merged risk scores on `(nameOrig, nameDest)` | Duplicated rows when a pair transacted twice | Row-aligned merge |

---

## Production System Design (target architecture — not implemented here)

This is how the models would sit in a real-time system. The repo runs batch, on a single machine.

```
                 ┌─────────────────┐
Transaction API →│   Kafka Topic   │→ Feature Store (Redis, <1ms)
                 └────────┬────────┘
                          │
               ┌──────────▼──────────┐    ┌──────────────────┐
               │   Stream Processor  │───►│  GraphSAGE Model │
               │   Apache Flink      │    │  TorchServe API  │
               │   <50ms processing  │    └────────┬─────────┘
               └──────────┬──────────┘             │
                          └─────────────┬───────────┘
                                        │
               ┌────────────────────────▼──────────────────┐
               │            Risk Scoring Service           │
               │   RF(40%) + GNN(30%) + IF(20%) + Rules    │
               │   SLA: <50ms card present                 │
               │        <200ms online transactions         │
               └────────────────────┬──────────────────────┘
                                    │
               ┌────────────────────▼──────────────────────┐
               │             Decision Engine               │
               │  CRITICAL → auto-block + SAR/CTR filing  │
               │  HIGH     → analyst review queue          │
               │  MEDIUM   → enhanced monitoring           │
               │  LOW      → auto-approve                  │
               └───────────────────────────────────────────┘
```

---

## MLflow Experiment Tracking

Every training run is automatically logged. Compare experiments, reproduce results, and deploy registered models.

```bash
# After running Part 2, launch the MLflow UI
mlflow ui

# Open http://localhost:5000
```

**What is logged per run:**

| Category | Items Logged |
|----------|-------------|
| Parameters | n_estimators, max_depth, min_samples_leaf, class_weight, train_size, n_features, fraud_rate |
| Metrics | AUC-ROC, AUC-PR, F1, precision, recall, TP, FP, FN, TN |
| Artifacts | feature_importances.csv, trained model (loadable for inference) |
| Tags | dataset, model_type, pipeline_step, author |

**Load a saved model for inference:**
```python
import mlflow.sklearn

model = mlflow.sklearn.load_model("runs:/<run_id>/model")
fraud_probs = model.predict_proba(X_new)[:, 1]
```

---

## GNN Architecture Comparison

| Architecture | How It Aggregates | Inductive | Best For |
|-------------|-------------------|-----------|---------|
| GCN | Normalized mean of all neighbors | ✗ No | Static graphs, research baseline |
| GraphSAGE | Concatenates own features + neighbor mean | ✓ Yes | **Production** — handles new accounts |
| GAT | Learned attention weights per neighbor | ✓ Yes | When neighbor importance varies |

**Production recommendation: GraphSAGE** — handles new accounts not seen during training (inductive learning), scales to millions of nodes via neighbor sampling. The same family of models as Pinterest's PinSage (2018).

---

## Project Structure

```
project-3-network-graph/
├── README.md
├── requirements.txt
├── dashboard/
│   └── NetworkGraph.jsx                    ← React graph explorer
└── fraud-detection/
    ├── 01_data_and_graph.py                ← Graph construction + metrics
    ├── 02_anomaly_and_ml.py                ← ML layers + MLflow tracking
    ├── 03_explainability_and_alerts.py     ← SHAP + alerts + dashboard
    ├── 04_graph_neural_network.py          ← GCN / GraphSAGE / GAT vs. baselines
    └── 05_elliptic_benchmark.py            ← Real-data benchmark (Elliptic)
results/                                    ← JSON / Markdown metrics written by each part
```

---

## Installation

```bash
cd project-3-network-graph

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Mac/Linux

# Install all dependencies
pip install -r requirements.txt
```

### PyTorch Geometric (Part 4 only)

```bash
# CPU version
pip install torch torch-geometric

# GPU version — visit https://pytorch.org/get-started/locally
```

---

## Step-by-Step Execution

### Step 1 — Run Part 1 (Graph Construction)

```bash
python fraud-detection/01_data_and_graph.py
```

Outputs:
- `graph_metrics.csv` — PageRank, betweenness, clustering per account
- `preprocessed_transactions.csv` — feature-engineered transactions
- `fraud_graph_visualization.png` — community + fraud node graph

### Step 2 — Run Part 2 (ML + MLflow)

```bash
python fraud-detection/02_anomaly_and_ml.py
```

Outputs:
- `fraud_risk_scores.csv` — risk scores per transaction
- `fraud_model_results.png` — ROC curve, PR curve, feature importance
- MLflow run logged at `http://localhost:5000`

### Step 3 — View MLflow Dashboard

```bash
mlflow ui
# Open http://localhost:5000 in browser
```

### Step 4 — Run Part 3 (Explainability)

```bash
python fraud-detection/03_explainability_and_alerts.py
```

Outputs:
- `shap_summary.png` — SHAP feature importance
- `fraud_risk_dashboard.png` — executive dashboard

### Step 5 — Run Part 4 (GNN)

```bash
python fraud-detection/04_graph_neural_network.py
```

Outputs:
- `gnn_embeddings.png` — t-SNE fraud cluster visualization
- `gnn_training_history.png` — loss + AUC curves per architecture
- `gnn_final_comparison.png` — GCN vs GraphSAGE vs GAT
- `graphsage_fraud_model.pt` — saved model weights
- `enhanced_risk_scores.csv` — combined RF + GNN risk scores

### Step 6 — Run Part 5 (real data: Elliptic)

1. Download the dataset (free Kaggle account): https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
2. Unzip it, e.g. to `data/elliptic_bitcoin_dataset/` (three CSVs: features, classes, edgelist)
3. Run:

```bash
python fraud-detection/05_elliptic_benchmark.py --data-dir data/elliptic_bitcoin_dataset --seeds 3
# faster first pass on CPU:
python fraud-detection/05_elliptic_benchmark.py --data-dir data/elliptic_bitcoin_dataset --seeds 1 --skip-gat
# only the 93 local features (the harder, more realistic setting):
python fraud-detection/05_elliptic_benchmark.py --data-dir data/elliptic_bitcoin_dataset --features local
```

Outputs: `results/elliptic_results.md`, `results/elliptic_results.json`, `elliptic_f1_by_timestep.png`.

Expect the illicit F1 to collapse after time step ~43 for every model — a dark-market shutdown changed fraud behaviour (Weber et al., 2019). That is a real distribution-shift finding worth discussing, not a bug.

### Use Real PaySim Data

```python
# Download from: https://www.kaggle.com/datasets/ealaxi/paysim1
# In 01_data_and_graph.py, change:
PAYSIM_PATH = "PS_20174392719_1491204439457_log.csv"
```

---

## Output Files Summary

| File | Generated By | Description |
|------|-------------|-------------|
| `graph_metrics.csv` | Part 1 | Graph centrality metrics per account |
| `preprocessed_transactions.csv` | Part 1 | Feature-engineered dataset |
| `fraud_graph_visualization.png` | Part 1 | Community + fraud node graph |
| `fraud_model_results.png` | Part 2 | ROC, PR curve, feature importance |
| `fraud_risk_scores.csv` | Part 2 | Risk scores + tiers per transaction |
| `shap_summary.png` | Part 3 | SHAP feature importance |
| `fraud_risk_dashboard.png` | Part 3 | Executive summary dashboard |
| `gnn_embeddings.png` | Part 4 | t-SNE fraud cluster plot |
| `gnn_training_history.png` | Part 4 | Loss + AUC training curves |
| `gnn_final_comparison.png` | Part 4 | Architecture comparison |
| `graphsage_fraud_model.pt` | Part 4 | Saved GraphSAGE weights |
| `enhanced_risk_scores.csv` | Part 4 | RF + GNN combined scores |
| `rf_model.joblib` | Part 2 | Trained Random Forest + feature list (used by SHAP in Part 3) |
| `results/part2_metrics.json` | Part 2 | Held-out metrics (account-grouped split) |
| `results/gnn_results.json` | Part 4 | GNN vs. baselines, mean ± std over 5 seeds |
| `results/elliptic_results.md` / `.json` | Part 5 | Real-data benchmark table |
| `elliptic_f1_by_timestep.png` | Part 5 | Illicit F1 per test time step |

---

## Scalability

| Component | Current | At Scale |
|-----------|---------|----------|
| Graph size | ~1,600 nodes (synthetic) · ~203k (Elliptic) | hundreds of millions of nodes |
| Graph algorithms | NetworkX (single machine) | GraphX on Apache Spark |
| GNN training | Single GPU | Distributed PyTorch (DDP) |
| Model serving | Batch Python | TorchServe REST API (<50ms) |
| Graph database | In-memory | Neo4j / Amazon Neptune |
| Feature lookup | CSV join | Redis sub-millisecond |

---

## Regulatory Context

How these techniques relate to the rules a production system would have to meet. This is a portfolio project — it does not make any system compliant on its own; compliance depends on the surrounding processes, documentation and legal review.

| Regulation | Where this work is relevant |
|-----------|-------------------------------|
| **BSA / AML (US)** | Ring and layering detection is the kind of signal that feeds analyst review and SAR decisions |
| **Reg E (US)** | Faster scoring supports the timelines for handling unauthorized-transfer claims |
| **CFPB adverse action (US)** | SHAP reason codes are a starting point for explaining automated decisions |
| **GDPR Article 22 (EU)** | Per-decision explanations support "meaningful information about the logic involved" |
| **AMLD6 / EBA (EU)** | Graph features target placement and layering patterns; explainability supports model governance |
| **EU AI Act** | Explainability and monitoring are part of what high-risk systems need — not a substitute for a conformity assessment |

---

## Related Work

Published graph-ML systems this project draws ideas from (not claims about what any company runs today):

| Work | Idea used here |
|------|----------------|
| Hamilton et al., 2017 — GraphSAGE | Inductive neighbour aggregation for new accounts |
| Ying et al., 2018 — PinSage (Pinterest) | GraphSAGE-style models at web scale |
| Weber et al., 2019 — Elliptic dataset | Real AML benchmark, temporal split, RF vs. GCN comparison |
| Kipf & Welling, 2017 — GCN; Veličković et al., 2018 — GAT | The other two architectures compared |

---

## Known Limitations

| Limitation | Impact | Fix |
|-----------|--------|-----|
| Parts 1–4 use synthetic data | Scores reflect the generator, not real fraud | Part 5 (Elliptic); real PaySim via `PAYSIM_PATH` |
| Small synthetic graph (~70 fraud accounts) | Wide error bars between seeds | Report mean ± std; use Elliptic for conclusions |
| Transductive GNN evaluation on synthetic data | Test nodes are present (unlabelled) during training | Elliptic uses a temporal split; an inductive split is a next step |
| Simplified Louvain (greedy) | Lower quality communities | Use `python-louvain` or `leidenalg` |
| GNN requires labeled data | Can't train without known fraud | Semi-supervised pretraining |
| No real-time graph updates | Full rebuild on new data | Streaming graph with Apache Flink |
| Part 4 needs PyTorch Geometric | Extra install step | See installation section above |

---

## Future Upgrades

- [ ] Temporal Graph Networks (TGN) for time-aware fraud detection
- [ ] Neo4j backend for production-scale graph queries
- [ ] FastAPI serving endpoint for real-time transaction scoring
- [ ] Automated bias audit across demographic groups
- [ ] Docker + Kubernetes deployment
- [ ] Apache Kafka integration for streaming transactions

---

## Interview Q&A

**Q: Why GraphSAGE over GCN for production fraud detection?**
GCN is transductive — it learns embeddings tied to specific node indices in the training graph. Add a new account and you must retrain. GraphSAGE learns an aggregation function applicable to any new node at inference time (inductive). In fraud detection, new accounts are created hourly and must be scored immediately. This is the same reason Pinterest chose GraphSAGE for PinSage — they needed to embed new pins that didn't exist at training time.

**Q: What is over-smoothing and how does your architecture prevent it?**
With too many GNN layers, all node embeddings converge to the same value — nodes lose individual identity as they aggregate from wider and wider neighborhoods. The architecture uses 3 layers with dropout (randomly zeros 30% of neurons) and batch normalization between layers, both of which reduce over-smoothing. In practice, 2–3 layers is optimal for most fraud graphs.

**Q: Your first version scored AUC 1.000. What happened?**
Label leakage. `fraud_tx_count` — how many of an account's transactions were labelled fraud — was a model input, and `fraud_tx_count > 0` is exactly the label. On top of that, the synthetic generator made fraud separable on every feature, the split was random by row, and early stopping watched the test set. I removed label-derived features (with an assert so they can't come back), rebuilt the generator so the classes overlap, split by account, added a validation set, ran 5 seeds, and added no-graph baselines. Then I moved the headline evaluation to a real dataset (Elliptic) with a temporal split.

**Q: How does SHAP relate to GDPR Article 22?**
Article 22 and the related transparency articles require meaningful information about the logic behind significant automated decisions. SHAP TreeExplainer gives a per-feature contribution for each decision — turning a score of 0.87 into "flagged mainly because: sender balance drains (+0.10), destination clustering (+0.11)…". That is a useful building block for reason codes, but it is not compliance by itself: explanations have to be faithful, understandable to the person affected, and backed by human review and documentation.

**Q: What is the Brandes algorithm and why is it used?**
Brandes (2001) is the fastest known exact algorithm for betweenness centrality — O(VE) vs the naive O(V³). It runs BFS from every node to find shortest paths and path counts (sigma), then back-propagates to accumulate betweenness (delta). For a graph with 10K nodes and 50K edges: naive = 1 trillion operations, Brandes = 500 million — 2,000x faster.

**Q: Why is AUC-PR more informative than AUC-ROC for fraud?**
With 99% legitimate transactions, a model predicting "everything is legitimate" gets AUC-ROC = 0.5 but appears fine on accuracy (99%). AUC-PR directly measures performance on the rare positive class — it's the area under the precision-recall curve, which is much harder to game on imbalanced data. Any serious fraud detection paper reports AUC-PR as the primary metric.

**Q: How does MLflow help in a real ML team?**
Three things: reproducibility (every experiment logged with exact parameters — anyone can reproduce any result), comparison (50 model variants compared side-by-side on identical metrics), and deployment (models registered with versions, rollback is one command if v3 degrades in production).
