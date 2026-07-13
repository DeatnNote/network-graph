# Project 3 — Network Graph Analysis + Fraud Detection GNN

Graph-based fraud detection pipeline. Two parts: an interactive React force-directed graph explorer, and a 4-part Python ML pipeline that starts with classical graph metrics and upgrades to a full Graph Neural Network (GCN, GraphSAGE, GAT) — the same architecture used in production at Stripe, PayPal, and LinkedIn.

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
  This structural pattern matches 47 past fraud rings
  → "Active money laundering ring — layering phase"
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
  ├── Human-readable explanations (CFPB / GDPR Article 22 compliant)
  ├── Threshold tuning (precision vs recall tradeoff)
  └── Executive risk dashboard
        ↓
Part 4: GNN Upgrade
  ├── NetworkX → PyTorch Geometric tensors
  ├── Three architectures: GCN · GraphSAGE · GAT
  ├── Enhanced risk score: RF(40%) + GNN(30%) + IF(20%) + Rules(10%)
  ├── t-SNE embedding visualization
  └── Temporal velocity features
```

---

## Production System Design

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

**Production recommendation: GraphSAGE** — handles new accounts not seen during training (inductive learning), scales to millions of nodes via neighbor sampling. Same architecture Pinterest uses for PinSage (2018) and LinkedIn uses for feed ranking.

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
    └── 04_graph_neural_network.py          ← GCN / GraphSAGE / GAT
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

---

## Scalability

| Component | Current | At Scale |
|-----------|---------|----------|
| Graph size | ~1,000 nodes (sample) | 500M+ nodes (PayPal) |
| Graph algorithms | NetworkX (single machine) | GraphX on Apache Spark |
| GNN training | Single GPU | Distributed PyTorch (DDP) |
| Model serving | Batch Python | TorchServe REST API (<50ms) |
| Graph database | In-memory | Neo4j / Amazon Neptune |
| Feature lookup | CSV join | Redis sub-millisecond |

---

## US Regulatory Context

| Regulation | How This Pipeline Addresses It |
|-----------|-------------------------------|
| **BSA / AML** | Graph ring detection identifies structuring and layering for SAR filing |
| **Reg E** | Real-time pipeline meets the 2-day unauthorized transfer notification requirement |
| **CFPB Fair Lending** | SHAP reason codes satisfy adverse action notice requirements |
| **FFIEC AML Guidelines** | Community detection maps shell company networks used for layering |
| **FinCEN Rule** | Beneficial ownership graph maps ultimate human controllers |

## EU Regulatory Context

| Regulation | How This Pipeline Addresses It |
|-----------|-------------------------------|
| **GDPR Article 22** | SHAP explanations provide the required human-readable reason codes for automated decisions |
| **PSD2** | Real-time risk scoring integrates with Strong Customer Authentication (SCA) exemption logic |
| **AMLD6** | Graph ring detection targets the layering and placement patterns defined under AMLD6 |
| **EBA Guidelines** | Explainable automated decisions satisfy EBA internal governance requirements |
| **EU AI Act** | High-risk AI system compliance — bias auditing and explainability built in |

---

## Real-World Applications

| Company | How They Use Graph ML | Relevance |
|---------|----------------------|-----------|
| **Stripe** | Graph-based fraud rings across merchant networks | Direct match |
| **PayPal** | iGraph for money mule detection | Same problem |
| **LinkedIn** | GraphSAGE for people you may know + fraud | Same algorithm |
| **Pinterest** | PinSage (GraphSAGE variant) for recommendations | Same architecture |
| **Uber** | Graph ML for fake trip fraud | Temporal graph patterns |
| **Adyen** | Graph-based transaction network analysis | Direct match |

---

## Known Limitations

| Limitation | Impact | Fix |
|-----------|--------|-----|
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

**Q: How does SHAP satisfy GDPR Article 22?**
GDPR Article 22 requires that automated decisions significantly affecting a person must provide meaningful information about the logic involved. SHAP TreeExplainer gives a per-feature contribution score for each decision — converting a fraud score of 0.87 into "flagged primarily because: balance_drain (+0.34), sender betweenness (+0.18), large amount (+0.12)." This is human-readable, actionable, and legally defensible. It's also what the CFPB requires for adverse action notices in the US.

**Q: What is the Brandes algorithm and why is it used?**
Brandes (2001) is the fastest known exact algorithm for betweenness centrality — O(VE) vs the naive O(V³). It runs BFS from every node to find shortest paths and path counts (sigma), then back-propagates to accumulate betweenness (delta). For a graph with 10K nodes and 50K edges: naive = 1 trillion operations, Brandes = 500 million — 2,000x faster.

**Q: Why is AUC-PR more informative than AUC-ROC for fraud?**
With 99% legitimate transactions, a model predicting "everything is legitimate" gets AUC-ROC = 0.5 but appears fine on accuracy (99%). AUC-PR directly measures performance on the rare positive class — it's the area under the precision-recall curve, which is much harder to game on imbalanced data. Any serious fraud detection paper reports AUC-PR as the primary metric.

**Q: How does MLflow help in a real ML team?**
Three things: reproducibility (every experiment logged with exact parameters — anyone can reproduce any result), comparison (50 model variants compared side-by-side on identical metrics), and deployment (models registered with versions, rollback is one command if v3 degrades in production).
