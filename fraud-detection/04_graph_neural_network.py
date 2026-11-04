"""
=============================================================
FRAUD DETECTION PIPELINE — Part 4
Graph Neural Network Upgrade (PyTorch Geometric)
=============================================================

Reads outputs from Part 1:
  - graph_metrics.csv
  - preprocessed_transactions.csv

What this file covers:
  1. Convert NetworkX graph → PyTorch Geometric format
  2. Three GNN architectures (GCN, GraphSAGE, GAT)
  3. Training with class imbalance handling
  4. Evaluation vs. Random Forest baseline
  5. Embedding visualization (t-SNE)
  6. Integrate GNN scores into final risk score
  7. Temporal fraud pattern detection

Install requirements:
  pip install torch torch-geometric scikit-learn matplotlib

=============================================================
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
import os
import json

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

# ── Check if PyTorch Geometric is installed ───────────────────
try:
    from torch_geometric.data import Data
    from torch_geometric.nn import SAGEConv, GCNConv, GATConv
    from torch_geometric.utils import to_undirected, add_self_loops
    PYG_AVAILABLE = True
    print("PyTorch Geometric detected.")
except ImportError:
    PYG_AVAILABLE = False
    print("PyTorch Geometric not installed.")
    print("Run: pip install torch-geometric")
    print("Falling back to pure-PyTorch GNN implementation.\n")


# ─────────────────────────────────────────────────────────────
# SECTION 1 — Build Graph Data Structures
# ─────────────────────────────────────────────────────────────

def load_graph_data():
    """
    Loads the outputs from Part 1 and reconstructs the graph
    in memory as both NetworkX (for structure) and tensors
    (for PyTorch).

    If Part 1 outputs don't exist, generates fresh sample data
    using the same logic as Part 1.
    """
    print("=" * 55)
    print("LOADING GRAPH DATA")
    print("=" * 55)

    try:
        metrics_df = pd.read_csv("graph_metrics.csv")
        df         = pd.read_csv("preprocessed_transactions.csv")
        print(f"  Loaded {len(df):,} transactions")
        print(f"  Loaded {len(metrics_df):,} node metrics")
    except FileNotFoundError:
        # (An older fallback generated node features directly from the label —
        #  e.g. betweenness + 0.25 * is_fraud — which is pure leakage. Removed.)
        raise SystemExit("Part 1 outputs not found — run 01_data_and_graph.py first.")

    return df, metrics_df


# ─────────────────────────────────────────────────────────────
# SECTION 2 — Convert to PyTorch Tensors
# ─────────────────────────────────────────────────────────────

LABEL_COLUMNS = ['fraud_tx_count', 'is_known_fraud']


def build_graph_tensors(df, metrics_df, seed=42):
    """
    Converts the transaction graph into PyTorch tensors.

    What we're building:
      x           — Node feature matrix  [N × F]
                    N = number of nodes, F = number of features
                    Each row = one account's feature vector

      edge_index  — Edge connectivity     [2 × E]
                    E = number of edges (unique account pairs)
                    Row 0 = source node indices
                    Row 1 = target node indices

      edge_attr   — Edge features         [E × 3]
                    Each edge gets: [log(total_amount), tx_count, fraud_count]

      y           — Node labels           [N]
                    1 = known fraud account, 0 = legitimate

      train_mask  — Boolean mask          [N]
                    True for nodes used in training

      test_mask   — Boolean mask          [N]
                    True for nodes used in evaluation
    """
    print("\n" + "=" * 55)
    print("BUILDING GRAPH TENSORS")
    print("=" * 55)

    # ── Step 1: Node list and index mapping ──────────────────
    # Every unique account ID in the dataset gets an integer index
    # sorted() so node order — and therefore every split — is identical across runs
    all_nodes = sorted(set(
        df['nameOrig'].tolist() + df['nameDest'].tolist()
    ))
    # Filter to only nodes that have metrics
    all_nodes = [n for n in all_nodes if n in metrics_df['node'].values]
    node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}
    n_nodes = len(all_nodes)
    print(f"  Nodes: {n_nodes:,}")

    # ── Step 2: Node feature matrix ──────────────────────────
    # These are the features each node (account) carries
    feature_cols = [
        'in_degree_cent',    # How many accounts send TO this one
        'out_degree_cent',   # How many accounts this one sends TO
        'betweenness',       # Bridge position in network
        'pagerank',          # Network-wide influence score
        'clustering',        # How interconnected neighbors are
        'balance_drains',    # Times this account drained to zero
        'log_total_sent',    # Volume features (label-free)
        'log_total_received',
        'tx_count',
    ]
    # fraud_tx_count used to be in this list. It counts the node's labelled
    # fraud transactions, so fraud_tx_count > 0  <=>  is_known_fraud == 1:
    # the model was given the answer, which is why every GNN scored 1.000.
    assert not set(feature_cols) & set(LABEL_COLUMNS), "label leakage"
    metrics_df = metrics_df.copy()
    metrics_df['log_total_sent'] = np.log1p(metrics_df['total_sent'])
    metrics_df['log_total_received'] = np.log1p(metrics_df['total_received'])

    # Filter metrics to only nodes in our list, in the same order
    metrics_indexed = metrics_df.set_index('node').reindex(all_nodes)

    # Build feature matrix — shape [N, 7]
    x_raw = metrics_indexed[feature_cols].fillna(0).values.astype(np.float32)

    # Normalize features to zero mean, unit variance
    # CRITICAL: GNNs are sensitive to feature scale, just like Isolation Forest
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw).astype(np.float32)
    # (Scaling uses all nodes' features but no labels — standard transductive setup.)

    x = torch.tensor(x_scaled, dtype=torch.float)
    print(f"  Node features: {x.shape}  (nodes × features)")

    # ── Step 3: Edge index ───────────────────────────────────
    # Build aggregated edge list (one edge per unique account pair)
    edge_agg = df.groupby(['nameOrig', 'nameDest']).agg(
        total_amount=('amount', 'sum'),
        tx_count=('amount', 'count'),
    ).reset_index()

    # Filter to edges where both endpoints are in our node list
    edge_agg = edge_agg[
        edge_agg['nameOrig'].isin(node_to_idx) &
        edge_agg['nameDest'].isin(node_to_idx)
    ]

    # Convert account names to integer indices
    src_indices = [node_to_idx[n] for n in edge_agg['nameOrig']]
    dst_indices = [node_to_idx[n] for n in edge_agg['nameDest']]

    # edge_index shape: [2, E]
    # Row 0 = all source node indices
    # Row 1 = all destination node indices
    edge_index = torch.tensor(
        [src_indices, dst_indices],
        dtype=torch.long
    )

    # ── Step 4: Edge features ────────────────────────────────
    # Each edge carries 2 features (a per-edge fraud count was removed: label leakage)
    edge_attr = torch.tensor(
        np.column_stack([
            np.log1p(edge_agg['total_amount'].values),  # log transform amount
            edge_agg['tx_count'].values,                 # number of transactions
        ]),
        dtype=torch.float
    )
    print(f"  Edges: {edge_index.shape[1]:,}  (unique account pairs)")
    print(f"  Edge features: {edge_attr.shape}")

    # ── Step 5: Node labels ──────────────────────────────────
    y = torch.tensor(
        metrics_indexed['is_known_fraud'].fillna(0).values.astype(np.long),
        dtype=torch.long
    )
    fraud_count = y.sum().item()
    print(f"  Fraud nodes: {fraud_count} ({fraud_count/n_nodes*100:.1f}%)")

    # ── Step 6: Train / validation / test masks (60/20/20, stratified) ──
    # Validation is used for early stopping; TEST is touched only once, at the end.
    # (Previously early stopping watched the test set, which selects the best
    #  epoch using test labels.)
    indices = np.arange(n_nodes)
    y_np = y.numpy()

    train_idx, rest_idx = train_test_split(
        indices, test_size=0.4, stratify=y_np, random_state=seed)
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=0.5, stratify=y_np[rest_idx], random_state=seed)

    train_mask = torch.zeros(n_nodes, dtype=torch.bool)
    val_mask   = torch.zeros(n_nodes, dtype=torch.bool)
    test_mask  = torch.zeros(n_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True

    print(f"  Train / val / test nodes: {train_mask.sum().item():,} / "
          f"{val_mask.sum().item():,} / {test_mask.sum().item():,} "
          f"(fraud in test: {int(y[test_mask].sum())})")

    # ── Step 7: Package as PyG Data object (if available) ────
    if PYG_AVAILABLE:
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            train_mask=train_mask,
            val_mask=val_mask,
            test_mask=test_mask,
        )
        # Add self-loops — each node can attend to its own features
        # This is standard practice and improves GNN performance
        data.edge_index, _ = add_self_loops(data.edge_index, num_nodes=n_nodes)
        print(f"  Self-loops added. Total edges: {data.edge_index.shape[1]:,}")
    else:
        # Fallback: plain dict for custom GNN
        data = {
            'x': x, 'edge_index': edge_index, 'edge_attr': edge_attr,
            'y': y, 'train_mask': train_mask, 'val_mask': val_mask, 'test_mask': test_mask,
            'num_nodes': n_nodes,
        }

    return data, node_to_idx, all_nodes, scaler


# ─────────────────────────────────────────────────────────────
# SECTION 3 — GNN Architectures
# ─────────────────────────────────────────────────────────────

# ── Architecture 1: GCN (Graph Convolutional Network) ────────
# The simplest GNN — averages neighbor features at each layer.
# Paper: Kipf & Welling, 2017 (most cited GNN paper)
#
# Message passing formula:
#   h_v^(l+1) = ReLU( W * mean( h_u^(l) for u in neighbors(v) ∪ {v} ) )
#
# Best for: small-medium graphs, when all neighbors are equally important
# Weakness: treats all neighbors equally (can't focus on suspicious ones)

class GCNFraud(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=2, dropout=0.3):
        super().__init__()
        """
        input_dim  — number of node features (7 in our case)
        hidden_dim — size of internal representations (64 numbers per node)
        output_dim — 2: one score for legit, one for fraud
        dropout    — randomly zeros 30% of neurons during training
                     (prevents overfitting)
        """
        if PYG_AVAILABLE:
            # GCNConv: aggregates neighbor features using normalized adjacency
            self.conv1 = GCNConv(input_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
            self.conv3 = GCNConv(hidden_dim, hidden_dim // 2)
        else:
            # Fallback: use linear layers (no message passing — for testing)
            self.conv1 = nn.Linear(input_dim, hidden_dim)
            self.conv2 = nn.Linear(hidden_dim, hidden_dim)
            self.conv3 = nn.Linear(hidden_dim, hidden_dim // 2)

        self.classifier = nn.Linear(hidden_dim // 2, output_dim)
        self.dropout     = nn.Dropout(dropout)
        self.batch_norm1 = nn.BatchNorm1d(hidden_dim)
        self.batch_norm2 = nn.BatchNorm1d(hidden_dim)

    def forward(self, x, edge_index):
        """
        Forward pass — runs the message passing.

        For each layer:
          1. Each node collects features from all its neighbors
          2. Aggregates them (mean in GCN)
          3. Applies a learnable weight matrix W
          4. ReLU activation (introduces non-linearity)
          5. Dropout (regularization during training)
          6. BatchNorm (stabilizes training)

        After 3 layers, each node has "seen" its 3-hop neighborhood.
        """
        if PYG_AVAILABLE:
            x = self.conv1(x, edge_index)
        else:
            x = self.conv1(x)

        x = self.batch_norm1(x)
        x = F.relu(x)
        x = self.dropout(x)

        if PYG_AVAILABLE:
            x = self.conv2(x, edge_index)
        else:
            x = self.conv2(x)

        x = self.batch_norm2(x)
        x = F.relu(x)
        x = self.dropout(x)

        if PYG_AVAILABLE:
            x = self.conv3(x, edge_index)
        else:
            x = self.conv3(x)

        x = F.relu(x)

        # Final classification: [N, hidden//2] → [N, 2]
        return self.classifier(x)

    def get_embeddings(self, x, edge_index):
        """
        Returns the node embeddings from the penultimate layer.
        These 32-dimensional vectors capture each account's
        structural identity in the network.
        Used for t-SNE visualization and similarity search.
        """
        if PYG_AVAILABLE:
            x = F.relu(self.batch_norm1(self.conv1(x, edge_index)))
            x = F.relu(self.batch_norm2(self.conv2(x, edge_index)))
            x = F.relu(self.conv3(x, edge_index))
        else:
            x = F.relu(self.batch_norm1(self.conv1(x)))
            x = F.relu(self.batch_norm2(self.conv2(x)))
            x = F.relu(self.conv3(x))
        return x


# ── Architecture 2: GraphSAGE ─────────────────────────────────
# Samples a fixed number of neighbors instead of using all of them.
# Paper: Hamilton et al., 2017 ("Inductive Representation Learning")
#
# Key difference from GCN:
#   - Concatenates own features WITH neighbor aggregate
#     (instead of just averaging)
#   - Can generalize to NEW nodes not seen during training
#     (inductive learning — critical for new fraud accounts)
#
# Best for: large graphs, new account detection, production systems
# This is what Pinterest, Uber, and LinkedIn use in production.

class GraphSAGEFraud(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=2, dropout=0.3):
        super().__init__()
        if PYG_AVAILABLE:
            # SAGEConv concatenates [own_features, neighbor_aggregate]
            # So the effective input to layer 2 is hidden_dim (after linear projection)
            self.conv1 = SAGEConv(input_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, hidden_dim)
            self.conv3 = SAGEConv(hidden_dim, hidden_dim // 2)
        else:
            self.conv1 = nn.Linear(input_dim, hidden_dim)
            self.conv2 = nn.Linear(hidden_dim, hidden_dim)
            self.conv3 = nn.Linear(hidden_dim, hidden_dim // 2)

        self.classifier = nn.Linear(hidden_dim // 2, output_dim)
        self.dropout     = nn.Dropout(dropout)
        self.bn1         = nn.BatchNorm1d(hidden_dim)
        self.bn2         = nn.BatchNorm1d(hidden_dim)

    def forward(self, x, edge_index):
        if PYG_AVAILABLE:
            x = F.relu(self.bn1(self.conv1(x, edge_index)))
            x = self.dropout(x)
            x = F.relu(self.bn2(self.conv2(x, edge_index)))
            x = self.dropout(x)
            x = F.relu(self.conv3(x, edge_index))
        else:
            x = F.relu(self.bn1(self.conv1(x)))
            x = self.dropout(x)
            x = F.relu(self.bn2(self.conv2(x)))
            x = self.dropout(x)
            x = F.relu(self.conv3(x))
        return self.classifier(x)

    def get_embeddings(self, x, edge_index):
        if PYG_AVAILABLE:
            x = F.relu(self.bn1(self.conv1(x, edge_index)))
            x = F.relu(self.bn2(self.conv2(x, edge_index)))
            x = F.relu(self.conv3(x, edge_index))
        else:
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            x = F.relu(self.conv3(x))
        return x


# ── Architecture 3: GAT (Graph Attention Network) ─────────────
# Learns WHICH neighbors to pay attention to.
# Paper: Veličković et al., 2018
#
# Key difference from GCN/SAGE:
#   - Computes an attention score for each neighbor
#   - High attention = this neighbor is important for my prediction
#   - Low attention = this neighbor's features don't matter much
#
# For fraud: a fraud account's legitimate-looking neighbor gets
# LOW attention; its suspicious neighbors get HIGH attention.
# The model automatically learns to focus on the suspicious ones.
#
# Best for: heterogeneous graphs, when neighbor importance varies a lot

class GATFraud(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, output_dim=2,
                 heads=4, dropout=0.3):
        """
        heads=4 means 4 parallel attention mechanisms.
        Each head learns to focus on different types of relationships.
        Outputs are concatenated: hidden_dim * heads = 128 features.
        """
        super().__init__()
        if PYG_AVAILABLE:
            # heads=4: 4 attention heads, each producing hidden_dim features
            # concat=True: concatenate head outputs → hidden_dim * heads
            self.conv1 = GATConv(input_dim, hidden_dim,
                                 heads=heads, dropout=dropout, concat=True)
            # Second layer: takes concatenated output from layer 1
            # concat=False: average head outputs instead of concatenating
            self.conv2 = GATConv(hidden_dim * heads, hidden_dim,
                                 heads=1, dropout=dropout, concat=False)
        else:
            self.conv1 = nn.Linear(input_dim, hidden_dim * heads)
            self.conv2 = nn.Linear(hidden_dim * heads, hidden_dim)

        self.classifier = nn.Linear(hidden_dim, output_dim)
        self.dropout     = nn.Dropout(dropout)
        self.bn1         = nn.BatchNorm1d(hidden_dim * heads)

    def forward(self, x, edge_index):
        x = self.dropout(x)

        if PYG_AVAILABLE:
            x = F.elu(self.bn1(self.conv1(x, edge_index)))
            # ELU instead of ReLU — works better with attention mechanisms
            x = self.dropout(x)
            x = F.elu(self.conv2(x, edge_index))
        else:
            x = F.elu(self.bn1(self.conv1(x)))
            x = self.dropout(x)
            x = F.elu(self.conv2(x))

        return self.classifier(x)

    def get_embeddings(self, x, edge_index):
        if PYG_AVAILABLE:
            x = F.elu(self.bn1(self.conv1(x, edge_index)))
            x = F.elu(self.conv2(x, edge_index))
        else:
            x = F.elu(self.bn1(self.conv1(x)))
            x = F.elu(self.conv2(x))
        return x


# ─────────────────────────────────────────────────────────────
# SECTION 4 — Training Engine
# ─────────────────────────────────────────────────────────────

def get_class_weights(y, train_mask):
    """
    Computes class weights to handle fraud/legit imbalance.

    Example: if 5% of nodes are fraud →
      fraud weight    = 1 / 0.05 = 20
      legit weight    = 1 / 0.95 = 1.05

    This makes the model treat each fraud example as if it were
    20 legitimate examples — forcing it to learn fraud patterns
    instead of just predicting "everything is legit."
    """
    y_train = y[train_mask].numpy()
    n_fraud = y_train.sum()
    n_legit = len(y_train) - n_fraud

    if n_fraud == 0:
        return torch.tensor([1.0, 1.0], dtype=torch.float)

    # Inverse frequency weighting
    weight_legit = 1.0 / (n_legit / len(y_train))
    weight_fraud = 1.0 / (n_fraud / len(y_train))

    # Normalize so weights average to 1
    total = weight_legit + weight_fraud
    return torch.tensor([weight_legit / total * 2,
                         weight_fraud / total * 2], dtype=torch.float)


def train_gnn(model, data, epochs=300, lr=0.005, patience=30, verbose=True):
    """
    Trains the GNN with:
    - Weighted cross-entropy loss (handles class imbalance)
    - Adam optimizer with weight decay (L2 regularization)
    - Early stopping (stops when validation loss stops improving)
    - Learning rate scheduler (reduces LR when stuck)

    Early stopping explanation:
      We track validation loss. If it doesn't improve for
      'patience' epochs, we stop training and restore the
      best weights. This prevents overfitting.
    """
    print(f"\nTraining {model.__class__.__name__}...")
    print(f"  Epochs: {epochs} | LR: {lr} | Early stopping patience: {patience}")

    # Get x and edge_index from data (handles both PyG and dict formats)
    if PYG_AVAILABLE and hasattr(data, 'x'):
        x, edge_index, y = data.x, data.edge_index, data.y
        train_mask, val_mask = data.train_mask, data.val_mask
    else:
        x, edge_index, y = data['x'], data['edge_index'], data['y']
        train_mask, val_mask = data['train_mask'], data['val_mask']

    # Class-weighted loss function
    class_weights = get_class_weights(y, train_mask)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Adam with weight decay — L2 regularization prevents overfitting
    # weight_decay=5e-4 adds a small penalty for large weights
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=5e-4
    )

    # Reduce learning rate by 50% when loss plateaus for 20 epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20
    )

    # Training history for plotting
    history = {
        'train_loss': [], 'val_loss': [],
        'train_auc': [],  'val_auc': [],
    }

    # Early stopping state
    best_val_loss = float('inf')
    best_weights  = None
    patience_counter = 0

    for epoch in range(epochs):
        # ── Training step ──
        model.train()
        optimizer.zero_grad()           # clear gradients from last step
        out = model(x, edge_index)      # forward pass: [N, 2] logits
        loss = criterion(out[train_mask], y[train_mask])  # only train nodes
        loss.backward()                 # backpropagation
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        # ^ gradient clipping prevents exploding gradients
        optimizer.step()                # update weights

        # ── Validation step ──
        model.eval()
        with torch.no_grad():  # no gradient computation needed for eval
            out_eval  = model(x, edge_index)
            val_loss  = criterion(out_eval[val_mask], y[val_mask])
            probs     = F.softmax(out_eval, dim=1)[:, 1]  # fraud probability

            # Compute AUC if we have both classes in the split
            try:
                train_auc = roc_auc_score(
                    y[train_mask].numpy(),
                    probs[train_mask].numpy()
                )
                val_auc = roc_auc_score(
                    y[val_mask].numpy(),
                    probs[val_mask].numpy()
                )
            except ValueError:
                train_auc = val_auc = 0.5

        scheduler.step(val_loss)

        history['train_loss'].append(loss.item())
        history['val_loss'].append(val_loss.item())
        history['train_auc'].append(train_auc)
        history['val_auc'].append(val_auc)

        # Print progress every 50 epochs
        if verbose and (epoch + 1) % 50 == 0:
            lr_now = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch+1:3d} | "
                  f"Train Loss: {loss.item():.4f} | "
                  f"Val Loss: {val_loss.item():.4f} | "
                  f"Val AUC: {val_auc:.4f} | "
                  f"LR: {lr_now:.5f}")

        # Early stopping check
        if val_loss.item() < best_val_loss:
            best_val_loss    = val_loss.item()
            best_weights     = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Restore best weights
    if best_weights is not None:
        model.load_state_dict(best_weights)
        print(f"  Restored best weights (val_loss={best_val_loss:.4f})")

    return model, history


# ─────────────────────────────────────────────────────────────
# SECTION 5 — Evaluation
# ─────────────────────────────────────────────────────────────

def evaluate_model(model, data, model_name="GNN", verbose=True):
    """
    Full evaluation of a trained GNN model.
    Reports the same metrics as Part 2 so we can compare
    directly against Random Forest.
    """
    if verbose:
        print(f"\n{'='*55}")
        print(f"EVALUATING: {model_name}")
        print(f"{'='*55}")

    if PYG_AVAILABLE and hasattr(data, 'x'):
        x, edge_index, y = data.x, data.edge_index, data.y
        test_mask = data.test_mask
    else:
        x, edge_index, y = data['x'], data['edge_index'], data['y']
        test_mask = data['test_mask']

    model.eval()
    with torch.no_grad():
        out   = model(x, edge_index)
        probs = F.softmax(out, dim=1)[:, 1]  # fraud probability per node
        preds = out.argmax(dim=1)             # 0 or 1 prediction per node

    # Only evaluate on test nodes
    y_test    = y[test_mask].numpy()
    prob_test = probs[test_mask].numpy()
    pred_test = preds[test_mask].numpy()

    try:
        auc_roc = roc_auc_score(y_test, prob_test)
        auc_pr  = average_precision_score(y_test, prob_test)
    except ValueError:
        auc_roc = auc_pr = float('nan')
    from sklearn.metrics import f1_score
    f1 = f1_score(y_test, pred_test, zero_division=0)

    if verbose:
        print(f"\n  Test set: {len(y_test)} nodes ({y_test.sum()} fraud)")
        print(classification_report(y_test, pred_test,
                                    target_names=['Legit', 'Fraud'], zero_division=0))
        print(f"  AUC-ROC  : {auc_roc:.4f}")
        print(f"  AUC-PR   : {auc_pr:.4f}")
        cm = confusion_matrix(y_test, pred_test, labels=[0, 1])
        print(f"  Confusion matrix [[TN FP] [FN TP]]: {cm.tolist()}")

    return {
        'auc_roc': auc_roc,
        'auc_pr': auc_pr,
        'f1': f1,
        'probs': probs.numpy(),       # full graph probabilities
        'preds': preds.numpy(),
        'y_test': y_test,
        'prob_test': prob_test,
    }


def feature_only_baselines(data, seed):
    """
    The question a GNN has to answer: does message passing beat a model that
    sees the SAME node features but no neighbours? We train Logistic Regression
    and Random Forest on the train nodes and score the same test nodes.
    """
    x = (data.x if hasattr(data, 'x') else data['x']).numpy()
    y = (data.y if hasattr(data, 'y') else data['y']).numpy()
    tr = (data.train_mask if hasattr(data, 'train_mask') else data['train_mask']).numpy()
    te = (data.test_mask if hasattr(data, 'test_mask') else data['test_mask']).numpy()
    out = {}
    for name, clf in {
        "LogReg (no graph)": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "RandomForest (no graph)": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=seed, n_jobs=-1),
    }.items():
        clf.fit(x[tr], y[tr])
        p = clf.predict_proba(x[te])[:, 1]
        from sklearn.metrics import f1_score
        out[name] = {"auc_roc": roc_auc_score(y[te], p),
                     "auc_pr": average_precision_score(y[te], p),
                     "f1": f1_score(y[te], (p >= 0.5).astype(int), zero_division=0)}
    return out


def summarize_runs(all_runs):
    """mean ± std over seeds for every model."""
    summary = {}
    for name, runs in all_runs.items():
        summary[name] = {
            m: {"mean": float(np.nanmean([r[m] for r in runs])),
                "std": float(np.nanstd([r[m] for r in runs]))}
            for m in ("auc_roc", "auc_pr", "f1")
        }
    return summary


def compare_models(results_dict):
    """
    Side-by-side comparison of all trained models.
    Shows which architecture works best on this data.
    """
    print(f"\n{'='*55}")
    print("MODEL COMPARISON")
    print(f"{'='*55}")
    print(f"  {'Model':<26} {'AUC-ROC':>15} {'AUC-PR':>15} {'F1@0.5':>15}")
    print(f"  {'-'*74}")
    for name, res in results_dict.items():
        cells = [f"{res[m]['mean']:.3f} ± {res[m]['std']:.3f}" for m in ('auc_roc', 'auc_pr', 'f1')]
        print(f"  {name:<26} {cells[0]:>15} {cells[1]:>15} {cells[2]:>15}")
    print(f"\n  mean ± std over seeds (different train/val/test splits).")
    print(f"  AUC-PR is the headline metric for imbalanced fraud data.")


# ─────────────────────────────────────────────────────────────
# SECTION 6 — Embedding Visualization
# ─────────────────────────────────────────────────────────────

def visualize_embeddings(model, data, all_nodes, model_name="GraphSAGE"):
    """
    Uses t-SNE to project the 32-dimensional node embeddings
    down to 2D so we can see them.

    What we expect to see:
    - Fraud nodes (red) cluster together
    - Legit nodes (blue) form a separate cloud
    - The better the GNN, the cleaner the separation

    This is the most visually impressive output — it shows the
    GNN has learned a meaningful representation of fraud structure.
    """
    print(f"\nGenerating embedding visualization ({model_name})...")

    if PYG_AVAILABLE and hasattr(data, 'x'):
        x, edge_index, y = data.x, data.edge_index, data.y
    else:
        x, edge_index, y = data['x'], data['edge_index'], data['y']

    model.eval()
    with torch.no_grad():
        embeddings = model.get_embeddings(x, edge_index).numpy()

    # t-SNE: reduces high-dimensional embeddings to 2D
    # perplexity controls the balance between local and global structure
    # Higher perplexity = more global structure preserved
    print(f"  Running t-SNE on {len(embeddings)} × {embeddings.shape[1]} embeddings...")
    tsne = TSNE(
        n_components=2,
        perplexity=min(30, len(embeddings) - 1),
        max_iter=1000,
        random_state=42
    )
    emb_2d = tsne.fit_transform(embeddings)

    y_np = y.numpy()
    fraud_mask = y_np == 1
    legit_mask = y_np == 0

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.patch.set_facecolor('#0a0e17')
    fig.suptitle(f"Node Embeddings — {model_name}", color='#94a3b8',
                 fontsize=14, y=1.01)

    # Left: fraud vs legit coloring
    ax1 = axes[0]
    ax1.set_facecolor('#0a0e17')
    ax1.set_title("Fraud vs. Legitimate Accounts", color='#94a3b8', fontsize=11)

    ax1.scatter(emb_2d[legit_mask, 0], emb_2d[legit_mask, 1],
               c='#3b82f6', alpha=0.3, s=20, label=f'Legit ({legit_mask.sum()})')
    ax1.scatter(emb_2d[fraud_mask, 0], emb_2d[fraud_mask, 1],
               c='#ef4444', alpha=0.9, s=60, label=f'Fraud ({fraud_mask.sum()})',
               edgecolors='#fca5a5', linewidths=0.5)

    ax1.legend(fontsize=9, facecolor='#0d1520', labelcolor='#94a3b8',
               edgecolor='#1e2d40')
    ax1.set_xlabel("t-SNE dimension 1", color='#475569', fontsize=9)
    ax1.set_ylabel("t-SNE dimension 2", color='#475569', fontsize=9)
    ax1.tick_params(colors='#334155', labelsize=8)
    for spine in ax1.spines.values():
        spine.set_edgecolor('#1e2d40')

    ax1.text(0.02, 0.02,
             "Includes train nodes — a visual aid, not an evaluation",
             transform=ax1.transAxes, color='#334155', fontsize=8)

    # Right: color by account type / betweenness
    ax2 = axes[1]
    ax2.set_facecolor('#0a0e17')
    ax2.set_title("Colored by Betweenness Centrality", color='#94a3b8', fontsize=11)

    if PYG_AVAILABLE and hasattr(data, 'x'):
        betweenness_vals = data.x[:, 2].numpy()  # feature index 2 = betweenness
    else:
        betweenness_vals = data['x'][:, 2].numpy()

    scatter = ax2.scatter(
        emb_2d[:, 0], emb_2d[:, 1],
        c=betweenness_vals, cmap='plasma',
        alpha=0.6, s=25
    )
    plt.colorbar(scatter, ax=ax2, label='Betweenness (normalized)',
                 shrink=0.8)

    # Overlay fraud nodes with red rings
    ax2.scatter(emb_2d[fraud_mask, 0], emb_2d[fraud_mask, 1],
               facecolors='none', edgecolors='#ef4444',
               s=80, linewidths=1.5, label='Fraud nodes')
    ax2.legend(fontsize=9, facecolor='#0d1520', labelcolor='#94a3b8',
               edgecolor='#1e2d40')
    ax2.set_xlabel("t-SNE dimension 1", color='#475569', fontsize=9)
    ax2.tick_params(colors='#334155', labelsize=8)
    for spine in ax2.spines.values():
        spine.set_edgecolor('#1e2d40')

    plt.tight_layout()
    plt.savefig('gnn_embeddings.png', dpi=150,
                bbox_inches='tight', facecolor='#0a0e17')
    print("  Saved: gnn_embeddings.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# SECTION 7 — Training History Plots
# ─────────────────────────────────────────────────────────────

def plot_training_history(histories):
    """
    Plots loss and AUC curves for all trained models.
    Helps diagnose:
    - Overfitting: train AUC >> val AUC
    - Underfitting: both AUCs are low
    - Good training: both AUCs converge and are high
    """
    print("\nPlotting training histories...")

    n_models = len(histories)
    fig, axes = plt.subplots(2, n_models, figsize=(6 * n_models, 8))
    if n_models == 1:
        axes = axes.reshape(2, 1)
    fig.patch.set_facecolor('#0a0e17')

    for col, (name, h) in enumerate(histories.items()):
        epochs = range(1, len(h['train_loss']) + 1)

        # Loss curve
        ax_loss = axes[0][col]
        ax_loss.set_facecolor('#0d1520')
        ax_loss.set_title(f"{name}\nLoss", color='#94a3b8', fontsize=10)
        ax_loss.plot(epochs, h['train_loss'], color='#3b82f6',
                    linewidth=1.5, label='Train', alpha=0.9)
        ax_loss.plot(epochs, h['val_loss'], color='#ef4444',
                    linewidth=1.5, label='Validation', alpha=0.9)
        ax_loss.legend(fontsize=8, facecolor='#0d1520',
                      labelcolor='#94a3b8', edgecolor='#1e2d40')
        ax_loss.set_xlabel("Epoch", color='#475569', fontsize=9)
        ax_loss.tick_params(colors='#475569', labelsize=8)
        for spine in ax_loss.spines.values():
            spine.set_edgecolor('#1e2d40')
        ax_loss.grid(color='#1e2d40', linewidth=0.5, alpha=0.5)

        # AUC curve
        ax_auc = axes[1][col]
        ax_auc.set_facecolor('#0d1520')
        ax_auc.set_title("AUC-ROC", color='#94a3b8', fontsize=10)
        ax_auc.plot(epochs, h['train_auc'], color='#3b82f6',
                   linewidth=1.5, label='Train', alpha=0.9)
        ax_auc.plot(epochs, h['val_auc'], color='#22c55e',
                   linewidth=1.5, label='Validation', alpha=0.9)
        ax_auc.axhline(0.5, color='#334155', linestyle='--',
                      linewidth=0.8, label='Random baseline')
        ax_auc.set_ylim([0, 1.05])
        ax_auc.legend(fontsize=8, facecolor='#0d1520',
                     labelcolor='#94a3b8', edgecolor='#1e2d40')
        ax_auc.set_xlabel("Epoch", color='#475569', fontsize=9)
        ax_auc.tick_params(colors='#475569', labelsize=8)
        for spine in ax_auc.spines.values():
            spine.set_edgecolor('#1e2d40')
        ax_auc.grid(color='#1e2d40', linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    plt.savefig('gnn_training_history.png', dpi=150,
                bbox_inches='tight', facecolor='#0a0e17')
    print("  Saved: gnn_training_history.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# SECTION 8 — Integrate GNN into Risk Score
# ─────────────────────────────────────────────────────────────

def integrate_gnn_scores(df, metrics_df, gnn_probs, node_to_idx,
                         best_model_name="GraphSAGE"):
    """
    Takes the GNN's per-node fraud probabilities and maps them
    back to transactions, then combines with the existing
    RF + IsolationForest + Rules risk score from Part 2.

    New weighting:
      RF score      40%  (was 60% — GNN takes some of its share)
      GNN score     30%  (NEW)
      Iso Forest    20%  (was 25%)
      Rules         10%  (was 15%)
    """
    print(f"\n{'='*55}")
    print("INTEGRATING GNN INTO RISK SCORE")
    print(f"{'='*55}")

    # Map GNN node-level scores back to transactions
    # Each transaction gets the max fraud probability
    # of its sender and receiver
    def get_node_score(account_id):
        idx = node_to_idx.get(account_id)
        if idx is None:
            return 0.0
        return float(gnn_probs[idx])

    df['gnn_orig_score'] = df['nameOrig'].apply(get_node_score)
    df['gnn_dest_score'] = df['nameDest'].apply(get_node_score)

    # Transaction GNN score = max of sender and receiver scores
    # If either party is suspicious, the transaction is suspicious
    df['gnn_tx_score'] = df[['gnn_orig_score', 'gnn_dest_score']].max(axis=1)

    print(f"\n  GNN score stats:")
    print(f"  Mean score (legit): "
          f"{df[df['isFraud']==0]['gnn_tx_score'].mean():.4f}")
    print(f"  Mean score (fraud): "
          f"{df[df['isFraud']==1]['gnn_tx_score'].mean():.4f}")

    # Try to load existing risk scores from Part 2
    try:
        existing = pd.read_csv("fraud_risk_scores.csv")
        # Part 2 writes one row per transaction in the same order as
        # preprocessed_transactions.csv, so align by position. (Merging on
        # [nameOrig, nameDest] duplicated rows whenever a pair transacted twice.)
        assert len(existing) == len(df), "re-run Part 2 after Part 1"
        merged = df.reset_index(drop=True).copy()
        for c in ['rf_score', 'iso_score', 'rule_flags', 'split']:
            if c in existing.columns:
                merged[c] = existing[c].values

        # New weighted combination with GNN
        merged['enhanced_risk_score'] = (
            0.40 * (merged['rf_score'] / 100) +       # RF: 40%
            0.30 * merged['gnn_tx_score'] +            # GNN: 30% (NEW)
            0.20 * (merged['iso_score'] / 100) +       # Iso: 20%
            0.10 * (merged['rule_flags'] /
                    merged['rule_flags'].max().clip(1)) # Rules: 10%
        ) * 100

        # No AUC is reported for the blend: GNN probabilities include nodes the
        # GNN was trained on, so scoring the blend would be an in-sample number.
        print("  Blend saved for the dashboard; it is NOT a held-out evaluation.")
        merged.to_csv("enhanced_risk_scores.csv", index=False)
        print("  Saved: enhanced_risk_scores.csv")
        return merged

    except FileNotFoundError:
        print("  (fraud_risk_scores.csv not found — run Parts 1-3 first)")
        df['enhanced_risk_score'] = df['gnn_tx_score'] * 100
        return df


# ─────────────────────────────────────────────────────────────
# SECTION 9 — Temporal Pattern Detection
# ─────────────────────────────────────────────────────────────

def detect_temporal_patterns(df, window_hours=6):
    """
    Detects the VELOCITY of suspicious activity — how fast
    is the graph changing around a node?

    Real fraud rings have a characteristic lifecycle:
      Phase 1 (setup):    new accounts created, first connections
      Phase 2 (layering): rapid internal transfers to obscure origin
      Phase 3 (cashout):  money exits to external accounts
      Phase 4 (dormancy): accounts go quiet to avoid detection

    We detect these phases by looking at:
    - Transaction velocity: how fast is an account transacting?
    - New connection velocity: how fast are new edges forming?
    - Amount acceleration: is the average amount growing?
    """
    print(f"\n{'='*55}")
    print("TEMPORAL PATTERN DETECTION")
    print(f"{'='*55}")

    df = df.sort_values('step')

    # Rolling window: look at the last W time steps
    W = window_hours

    results = []
    for account in df['nameOrig'].unique():
        acct_txs = df[df['nameOrig'] == account].sort_values('step')

        for i, (_, row) in enumerate(acct_txs.iterrows()):
            # Window: transactions in the last W steps
            window = acct_txs[
                (acct_txs['step'] >= row['step'] - W) &
                (acct_txs['step'] <= row['step'])
            ]

            results.append({
                'nameOrig':     account,
                'step':         row['step'],
                'isFraud':      row['isFraud'],
                'amount':       row['amount'],
                # Velocity features
                'tx_velocity':  len(window),
                'amt_velocity': window['amount'].sum(),
                'amt_accel':    window['amount'].diff().mean() if len(window) > 1 else 0,
                'unique_dests': window['nameDest'].nunique(),
                # Balance drain velocity
                'drain_rate':   window.get('balance_drain',
                                pd.Series([0])).mean() if 'balance_drain' in window else 0,
            })

    temporal_df = pd.DataFrame(results)

    # Flag accounts with suspicious velocity
    temporal_df['velocity_flag'] = (
        (temporal_df['tx_velocity'] > temporal_df['tx_velocity'].quantile(0.95)) &
        (temporal_df['drain_rate'] > 0.3)
    ).astype(int)

    fraud_velocity = temporal_df[temporal_df['isFraud'] == 1]['tx_velocity'].mean()
    legit_velocity = temporal_df[temporal_df['isFraud'] == 0]['tx_velocity'].mean()

    print(f"  Average transaction velocity:")
    print(f"    Fraud accounts: {fraud_velocity:.2f} tx per {W}-step window")
    print(f"    Legit accounts: {legit_velocity:.2f} tx per {W}-step window")
    print(f"    Velocity ratio: {fraud_velocity/max(legit_velocity,0.01):.1f}x higher for fraud")
    print(f"\n  Velocity-flagged transactions: {temporal_df['velocity_flag'].sum()}")

    # Correlation with fraud
    if temporal_df['isFraud'].sum() > 0:
        flag_precision = (
            temporal_df[temporal_df['velocity_flag'] == 1]['isFraud'].mean()
        )
        print(f"  Velocity flag precision: {flag_precision:.3f}")

    temporal_df.to_csv("temporal_features.csv", index=False)
    print("  Saved: temporal_features.csv")
    return temporal_df


# ─────────────────────────────────────────────────────────────
# SECTION 10 — Final Comparison Visualization
# ─────────────────────────────────────────────────────────────

def visualize_final_comparison(results_dict, histories):
    """
    Final summary chart comparing all 3 GNN architectures.
    """
    print("\nGenerating final comparison chart...")

    fig, axes = plt.subplots(1, 3, figsize=(20, 6), gridspec_kw={"width_ratios": [1.6, 1, 0.8]})
    fig.patch.set_facecolor('#0a0e17')
    fig.suptitle("GNN vs. Feature-Only Baselines — Fraud Detection (synthetic data)",
                 color='#94a3b8', fontsize=14, y=1.02)

    bg   = '#0d1520'
    grid = '#1e2d40'
    text = '#94a3b8'

    model_names = list(results_dict.keys())
    colors = ['#3b82f6', '#22c55e', '#a78bfa']

    # ── AUC comparison bars ──
    ax1 = axes[0]
    ax1.set_facecolor(bg)
    ax1.set_title("Test AUC-ROC & AUC-PR (mean ± std over seeds)", color=text, fontsize=11)

    x_pos  = np.arange(len(model_names))
    width  = 0.35
    rocs   = [results_dict[m]['auc_roc']['mean'] for m in model_names]
    prs    = [results_dict[m]['auc_pr']['mean']  for m in model_names]
    roc_sd = [results_dict[m]['auc_roc']['std'] for m in model_names]
    pr_sd  = [results_dict[m]['auc_pr']['std']  for m in model_names]

    bars1 = ax1.bar(x_pos - width/2, rocs, width, yerr=roc_sd, ecolor=text, capsize=3,
                    label='AUC-ROC', color='#3b82f6', alpha=0.85)
    bars2 = ax1.bar(x_pos + width/2, prs, width, yerr=pr_sd, ecolor=text, capsize=3,
                    label='AUC-PR',  color='#22c55e', alpha=0.85)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([m.replace(' (no graph)', '\n(no graph)') for m in model_names],
                        color=text, fontsize=8)
    ax1.set_ylim([0, 1.1])
    ax1.set_ylabel("Score", color=text, fontsize=9)
    ax1.legend(fontsize=9, facecolor=bg, labelcolor=text, edgecolor=grid)
    ax1.tick_params(colors=text, labelsize=8)
    for spine in ax1.spines.values(): spine.set_edgecolor(grid)
    ax1.grid(axis='y', color=grid, linewidth=0.5, alpha=0.5)

    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.04,
                f'{bar.get_height():.3f}',
                ha='center', va='bottom', color=text, fontsize=8)

    # ── Val AUC learning curves ──
    ax2 = axes[1]
    ax2.set_facecolor(bg)
    ax2.set_title("Validation AUC During Training", color=text, fontsize=11)

    for i, (name, h) in enumerate(histories.items()):
        ax2.plot(h['val_auc'], color=colors[i % len(colors)],
                linewidth=2, label=name, alpha=0.9)
    ax2.axhline(0.5, color='#334155', linestyle='--',
               linewidth=0.8, label='Random baseline')
    ax2.set_xlabel("Epoch", color=text, fontsize=9)
    ax2.set_ylabel("Val AUC-ROC", color=text, fontsize=9)
    ax2.set_ylim([0, 1.05])
    ax2.legend(fontsize=9, facecolor=bg, labelcolor=text, edgecolor=grid)
    ax2.tick_params(colors=text, labelsize=8)
    for spine in ax2.spines.values(): spine.set_edgecolor(grid)
    ax2.grid(color=grid, linewidth=0.5, alpha=0.5)

    # ── Architecture summary ──
    ax3 = axes[2]
    ax3.set_facecolor(bg)
    ax3.set_title("Architecture Summary", color=text, fontsize=11)
    ax3.axis('off')

    summary = [
        ("GCN",       "Averages all neighbors",     "Simple, fast",         "No neighbor weighting"),
        ("GraphSAGE", "Samples + concatenates",      "Inductive, scalable",  "Fixed sample size"),
        ("GAT",       "Learns attention weights",    "Focuses on key links", "More params, slower"),
    ]

    y_pos = 0.92
    for name, mechanism, pro, con in summary:
        color = colors[["GCN", "GraphSAGE", "GAT"].index(name)]
        ax3.text(0.02, y_pos, f"● {name}", color=color,
                fontsize=11, fontweight='bold', transform=ax3.transAxes)
        ax3.text(0.05, y_pos - 0.06, f"How: {mechanism}",
                color='#64748b', fontsize=8, transform=ax3.transAxes)
        ax3.text(0.05, y_pos - 0.11, f"✓ {pro}",
                color='#22c55e', fontsize=8, transform=ax3.transAxes)
        ax3.text(0.05, y_pos - 0.16, f"✗ {con}",
                color='#ef4444', fontsize=8, transform=ax3.transAxes)
        y_pos -= 0.28

    ax3.text(0.02, 0.04,
             "Synthetic data — compare against the no-graph\n"
             "baselines before crediting message passing.",
             color='#475569', fontsize=8, transform=ax3.transAxes,
             style='italic')

    plt.tight_layout()
    plt.savefig('gnn_final_comparison.png', dpi=150,
                bbox_inches='tight', facecolor='#0a0e17')
    print("  Saved: gnn_final_comparison.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# MAIN — Run the full GNN pipeline
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 55)
    print("FRAUD DETECTION — PART 4: GRAPH NEURAL NETWORK")
    print("=" * 55)

    # 1. Load data
    df, metrics_df = load_graph_data()

    SEEDS = [0, 1, 2, 3, 4]
    all_runs = {}
    histories, trained_models = {}, {}

    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        print(f"\n{'#'*55}\n# SEED {seed}\n{'#'*55}")
        data, node_to_idx, all_nodes, scaler = build_graph_tensors(df, metrics_df, seed=seed)
        input_dim = (data.x if hasattr(data, 'x') else data['x']).shape[1]

        for name, res in feature_only_baselines(data, seed).items():
            all_runs.setdefault(name, []).append(res)

        for name, model in {
            "GCN":       GCNFraud(input_dim),
            "GraphSAGE": GraphSAGEFraud(input_dim),
            "GAT":       GATFraud(input_dim),
        }.items():
            trained, history = train_gnn(model, data, epochs=300, patience=30, verbose=(seed == SEEDS[0]))
            res = evaluate_model(trained, data, model_name=name, verbose=(seed == SEEDS[0]))
            all_runs.setdefault(name, []).append(res)
            if seed == SEEDS[0]:
                histories[name], trained_models[name] = history, (trained, data)

    # 4. Compare all models (mean ± std over seeds)
    summary = summarize_runs(all_runs)
    compare_models(summary)
    os.makedirs("results", exist_ok=True)
    with open("results/gnn_results.json", "w") as f:
        json.dump({"dataset": "synthetic (01_data_and_graph.py generator)",
                   "n_nodes": int(len(all_nodes)),
                   "n_fraud_nodes": int((data.y if hasattr(data, 'y') else data['y']).sum()),
                   "split": "stratified node split 60/20/20, early stopping on val",
                   "seeds": SEEDS, "results": summary}, f, indent=2)
    print("  Saved: results/gnn_results.json")
    results = {name: all_runs[name][0] for name in ("GCN", "GraphSAGE", "GAT")}
    data = trained_models["GraphSAGE"][1]

    # 5. Visualize training history
    plot_training_history(histories)

    # 6. Best model embeddings (GraphSAGE is usually best)
    best_model = trained_models["GraphSAGE"][0]
    visualize_embeddings(best_model, data, all_nodes, model_name="GraphSAGE")

    # 7. Integrate into risk score
    gnn_probs = results["GraphSAGE"]["probs"]
    enhanced  = integrate_gnn_scores(df, metrics_df, gnn_probs, node_to_idx)

    # 8. Temporal patterns
    temporal = detect_temporal_patterns(df)

    # 9. Final comparison chart
    visualize_final_comparison(summary, histories)

    # Save best model
    torch.save(best_model.state_dict(), "graphsage_fraud_model.pt")
    print("\nSaved: graphsage_fraud_model.pt")

    print("\n" + "=" * 55)
    print("PART 4 COMPLETE")
    print("=" * 55)
    print("\nOutput files:")
    print("  gnn_embeddings.png          — t-SNE node embedding clusters")
    print("  gnn_training_history.png    — Loss + AUC curves per model")
    print("  gnn_final_comparison.png    — Architecture comparison")
    print("  enhanced_risk_scores.csv    — RF + GNN combined scores")
    print("  temporal_features.csv       — Velocity-based features")
    print("  graphsage_fraud_model.pt    — Saved model weights")
    print("\nFor results on a REAL transaction graph, run 05_elliptic_benchmark.py")
