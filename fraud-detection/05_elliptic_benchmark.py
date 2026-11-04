"""
=============================================================
FRAUD DETECTION PIPELINE — Part 5
Real-data benchmark: Elliptic Bitcoin transaction graph
=============================================================

Parts 1-4 run on synthetic data, so their scores only show the pipeline
works. This script answers the real question — does message passing help
on a REAL labelled transaction graph? — using the Elliptic dataset
(Weber et al., 2019, "Anti-Money Laundering in Bitcoin").

  ~203k Bitcoin transactions (nodes), ~234k payment flows (edges)
  49 time steps (~2 weeks apart)
  ~4.5k illicit, ~42k licit, the rest unlabelled
  165 anonymised features per node (94 "local" + 71 neighbour-aggregated)

Download (free Kaggle account):
  https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
Unzip so the folder contains:
  elliptic_txs_features.csv   elliptic_txs_classes.csv   elliptic_txs_edgelist.csv

Run:
  python fraud-detection/05_elliptic_benchmark.py --data-dir data/elliptic_bitcoin_dataset
  python fraud-detection/05_elliptic_benchmark.py --data-dir ... --features local

Evaluation protocol (TEMPORAL — never random for this dataset):
  train : time steps 1-29     (labelled nodes)
  val   : time steps 30-34    (early stopping for GNNs, threshold choice)
  test  : time steps 35-49    (touched once, at the end)
All nodes, including unlabelled ones, take part in message passing.
The time step itself is never used as a feature.

Outputs:
  results/elliptic_results.json   — per-model metrics, mean ± std over seeds
  results/elliptic_results.md     — the same as a table
  elliptic_f1_by_timestep.png     — illicit F1 per test time step
=============================================================
"""

import argparse
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

TRAIN_END, VAL_END = 29, 34          # inclusive time-step boundaries
N_LOCAL = 93                         # local features after dropping time step


def load_part4_models():
    """Reuse the GCN / GraphSAGE / GAT classes and training loop from Part 4."""
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location(
        "gnn_part4", os.path.join(here, "04_graph_neural_network.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod.PYG_AVAILABLE:
        raise SystemExit("PyTorch Geometric is required: pip install torch-geometric")
    return mod


def load_elliptic(data_dir, feature_set):
    print(f"Loading Elliptic from {data_dir} ...")
    feats = pd.read_csv(os.path.join(data_dir, "elliptic_txs_features.csv"), header=None)
    classes = pd.read_csv(os.path.join(data_dir, "elliptic_txs_classes.csv"))
    edges = pd.read_csv(os.path.join(data_dir, "elliptic_txs_edgelist.csv"))

    feats.columns = ["txId", "time_step"] + [f"f{i}" for i in range(feats.shape[1] - 2)]
    classes.columns = ["txId", "class"]
    df = feats.merge(classes, on="txId", how="left")

    # 1 = illicit, 0 = licit, -1 = unknown (excluded from loss and metrics)
    label_map = {"1": 1, "2": 0, "unknown": -1, 1: 1, 2: 0}
    y = df["class"].map(label_map).fillna(-1).astype(int).values
    t = df["time_step"].values

    feat_cols = [c for c in df.columns if c.startswith("f")]
    if feature_set == "local":
        feat_cols = feat_cols[:N_LOCAL]
    X = df[feat_cols].values.astype(np.float32)

    idx = {tx: i for i, tx in enumerate(df["txId"].values)}
    src = edges.iloc[:, 0].map(idx)
    dst = edges.iloc[:, 1].map(idx)
    ok = src.notna() & dst.notna()
    edge_index = np.vstack([src[ok].astype(int).values, dst[ok].astype(int).values])

    labelled = y >= 0
    print(f"  Nodes: {len(df):,} | Edges: {edge_index.shape[1]:,} | Features: {X.shape[1]} ({feature_set})")
    print(f"  Labelled: {labelled.sum():,} (illicit {int((y == 1).sum()):,}, licit {int((y == 0).sum()):,})")
    return X, y, t, edge_index


def make_masks(y, t):
    lab = y >= 0
    train = lab & (t <= TRAIN_END)
    val = lab & (t > TRAIN_END) & (t <= VAL_END)
    test = lab & (t > VAL_END)
    for name, m in [("train", train), ("val", val), ("test", test)]:
        print(f"  {name:<5}: {m.sum():>6,} labelled nodes, illicit rate {y[m].mean():.3f}")
    return train, val, test


def scores(y_true, p, threshold):
    pred = (p >= threshold).astype(int)
    return {
        "auc_roc": float(roc_auc_score(y_true, p)),
        "auc_pr": float(average_precision_score(y_true, p)),
        "illicit_precision": float(precision_score(y_true, pred, zero_division=0)),
        "illicit_recall": float(recall_score(y_true, pred, zero_division=0)),
        "illicit_f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
    }


def best_threshold(y_val, p_val):
    """Pick the decision threshold that maximises illicit F1 on VALIDATION."""
    grid = np.linspace(0.05, 0.95, 37)
    f1s = [f1_score(y_val, (p_val >= g).astype(int), zero_division=0) for g in grid]
    return float(grid[int(np.argmax(f1s))])


class MLP(nn.Module):
    """Same depth/width as the GNNs, but no neighbours: isolates the graph's value."""
    def __init__(self, d, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, 2))

    def forward(self, x, edge_index=None):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--features", choices=["all", "local"], default="all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--skip-gat", action="store_true", help="GAT is the slowest on CPU")
    args = ap.parse_args()

    p4 = load_part4_models()
    from torch_geometric.data import Data
    from torch_geometric.utils import to_undirected

    X, y, t, edge_index = load_elliptic(args.data_dir, args.features)
    train, val, test = make_masks(y, t)

    # Scale with TRAIN statistics only
    scaler = StandardScaler().fit(X[train])
    Xs = scaler.transform(X).astype(np.float32)

    ei = to_undirected(torch.tensor(edge_index, dtype=torch.long), num_nodes=len(y))
    data = Data(x=torch.tensor(Xs), edge_index=ei, y=torch.tensor(y, dtype=torch.long),
                train_mask=torch.tensor(train), val_mask=torch.tensor(val),
                test_mask=torch.tensor(test))
    d = Xs.shape[1]

    runs, per_step = {}, {}
    test_steps = np.unique(t[test])

    def record(name, p_all):
        thr = best_threshold(y[val], p_all[val])
        runs.setdefault(name, []).append(scores(y[test], p_all[test], thr))
        f1_t = []
        for s in test_steps:
            m = test & (t == s)
            f1_t.append(f1_score(y[m], (p_all[m] >= thr).astype(int), zero_division=0))
        per_step.setdefault(name, []).append(f1_t)

    for seed in range(args.seeds):
        print(f"\n{'#' * 55}\n# SEED {seed}\n{'#' * 55}")
        torch.manual_seed(seed)
        np.random.seed(seed)

        t0 = time.time()
        lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xs[train], y[train])
        record("LogReg (no graph)", lr.predict_proba(Xs)[:, 1])
        # RF settings follow Weber et al. (2019): 50 trees, 50 max features
        rf = RandomForestClassifier(n_estimators=50, max_features=50, n_jobs=-1,
                                    random_state=seed).fit(X[train], y[train])
        record("RandomForest (no graph)", rf.predict_proba(X)[:, 1])
        print(f"  Baselines done in {time.time() - t0:.0f}s")

        models = {"MLP (no graph)": MLP(d), "GCN": p4.GCNFraud(d),
                  "GraphSAGE": p4.GraphSAGEFraud(d)}
        if not args.skip_gat:
            models["GAT"] = p4.GATFraud(d)
        for name, model in models.items():
            t0 = time.time()
            model, _ = p4.train_gnn(model, data, epochs=args.epochs, patience=30, verbose=False)
            model.eval()
            with torch.no_grad():
                p_all = F.softmax(model(data.x, data.edge_index), dim=1)[:, 1].numpy()
            record(name, p_all)
            r = runs[name][-1]
            print(f"  {name:<24} AUC-PR {r['auc_pr']:.3f}  illicit F1 {r['illicit_f1']:.3f}"
                  f"  ({time.time() - t0:.0f}s)")

    # ── Summaries ──
    metrics = ["auc_pr", "auc_roc", "illicit_f1", "illicit_precision", "illicit_recall"]
    summary = {n: {m: {"mean": float(np.mean([r[m] for r in rs])),
                       "std": float(np.std([r[m] for r in rs]))} for m in metrics}
               for n, rs in runs.items()}

    os.makedirs("results", exist_ok=True)
    meta = {"dataset": "Elliptic Bitcoin (Weber et al. 2019)", "features": args.features,
            "split": f"temporal: train t<={TRAIN_END}, val t{TRAIN_END + 1}-{VAL_END}, test t>{VAL_END}",
            "threshold": "chosen on validation to maximise illicit F1",
            "seeds": args.seeds, "n_test_labelled": int(test.sum()),
            "n_test_illicit": int((y[test] == 1).sum())}
    with open("results/elliptic_results.json", "w") as f:
        json.dump({**meta, "results": summary,
                   "f1_by_test_timestep": {n: np.mean(v, axis=0).tolist() for n, v in per_step.items()},
                   "test_timesteps": test_steps.tolist()}, f, indent=2)

    lines = [f"# Elliptic benchmark ({args.features} features)", "",
             f"Split: {meta['split']}. Threshold: {meta['threshold']}. "
             f"Mean ± std over {args.seeds} seeds. Test set: {meta['n_test_labelled']:,} labelled "
             f"transactions, {meta['n_test_illicit']:,} illicit.", "",
             "| Model | AUC-PR | AUC-ROC | Illicit F1 | Precision | Recall |",
             "|---|---|---|---|---|---|"]
    for n, s in summary.items():
        lines.append(f"| {n} | " + " | ".join(f"{s[m]['mean']:.3f} ± {s[m]['std']:.3f}"
                                              for m in metrics) + " |")
    open("results/elliptic_results.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))

    # ── F1 by time step (shows the dark-market shutdown around step 43) ──
    plt.figure(figsize=(10, 4.5))
    for n, v in per_step.items():
        plt.plot(test_steps, np.mean(v, axis=0), marker="o", lw=1.5, label=n)
    plt.xlabel("Test time step")
    plt.ylabel("Illicit F1")
    plt.title(f"Elliptic — illicit F1 per test time step ({args.features} features)")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("elliptic_f1_by_timestep.png", dpi=150)
    print("\nSaved: results/elliptic_results.json, results/elliptic_results.md, "
          "elliptic_f1_by_timestep.png")


if __name__ == "__main__":
    main()
