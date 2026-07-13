"""
=============================================================
FRAUD DETECTION PIPELINE — Part 1
Data Loading, Preprocessing & Graph Construction
=============================================================

Dataset: PaySim (synthetic mobile money transactions)
Download from: https://www.kaggle.com/datasets/ealaxi/paysim1
File: PS_20174392719_1491204439457_log.csv (~500MB)

Or use the small sample we generate below if you don't have
the dataset yet — it mimics the exact same structure.
=============================================================
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
import os

warnings.filterwarnings("ignore")
np.random.seed(42)


# ─────────────────────────────────────────────────────────────
# STEP 1 — Load or Generate Data
# ─────────────────────────────────────────────────────────────

def generate_sample_data(n_legit=800, n_fraud=200):
    """
    Generates a realistic PaySim-like dataset when you don't
    have the real Kaggle file yet.

    PaySim columns:
      step        — hour of simulation (1–743)
      type        — PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN
      amount      — transaction amount in local currency
      nameOrig    — sender account ID (e.g. C1234567890)
      oldbalanceOrg   — sender balance before transaction
      newbalanceOrig  — sender balance after transaction
      nameDest    — receiver account ID (C or M prefix)
      oldbalanceDest  — receiver balance before transaction
      newbalanceDest  — receiver balance after transaction
      isFraud     — 1 if this transaction is fraudulent
      isFlaggedFraud  — 1 if system flagged it (rule-based)
    """
    print("Generating sample PaySim-like dataset...")

    rows = []

    # --- Legitimate transactions ---
    legit_accounts = [f"C{np.random.randint(1_000_000_000, 9_000_000_000, dtype=np.int64)}" for _ in range(150)]
    merchant_accounts = [f"M{np.random.randint(1_000_000, 9_000_000, dtype=np.int64)}" for _ in range(30)]

    for _ in range(n_legit):
        tx_type = np.random.choice(
            ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN"],
            p=[0.5, 0.2, 0.2, 0.1]
        )
        amount = np.random.lognormal(mean=6, sigma=1.5)  # realistic distribution
        orig = np.random.choice(legit_accounts)

        if tx_type == "PAYMENT":
            dest = np.random.choice(merchant_accounts)
        else:
            dest = np.random.choice(legit_accounts)

        old_bal = np.random.uniform(amount, amount * 5)
        rows.append({
            "step": np.random.randint(1, 743),
            "type": tx_type,
            "amount": round(amount, 2),
            "nameOrig": orig,
            "oldbalanceOrg": round(old_bal, 2),
            "newbalanceOrig": round(max(0, old_bal - amount), 2),
            "nameDest": dest,
            "oldbalanceDest": round(np.random.uniform(0, 50000), 2),
            "newbalanceDest": round(np.random.uniform(0, 50000), 2),
            "isFraud": 0,
            "isFlaggedFraud": 0,
        })

    # --- Fraudulent ring transactions ---
    # Fraud pattern: small set of accounts pass money in a ring,
    # then cash out through mule accounts
    fraud_ring_size = 8
    fraud_ring = [f"C{np.random.randint(1_000_000_000, 9_000_000_000, dtype=np.int64)}" for _ in range(fraud_ring_size)]
    mule_accounts = [f"C{np.random.randint(1_000_000_000, 9_000_000_000, dtype=np.int64)}" for _ in range(5)]

    for _ in range(n_fraud):
        # Ring internal transfer
        if np.random.random() < 0.6:
            orig = np.random.choice(fraud_ring)
            dest = np.random.choice([a for a in fraud_ring if a != orig])
            amount = np.random.uniform(5000, 50000)  # large suspicious amounts
        else:
            # Cash out via mule
            orig = np.random.choice(fraud_ring)
            dest = np.random.choice(mule_accounts)
            amount = np.random.uniform(10000, 100000)

        old_bal = amount + np.random.uniform(0, 1000)
        rows.append({
            "step": np.random.randint(1, 200),  # clustered in time
            "type": np.random.choice(["TRANSFER", "CASH_OUT"]),
            "amount": round(amount, 2),
            "nameOrig": orig,
            "oldbalanceOrg": round(old_bal, 2),
            "newbalanceOrig": 0.0,   # drains to zero — classic fraud signal
            "nameDest": dest,
            "oldbalanceDest": 0.0,
            "newbalanceDest": round(amount, 2),
            "isFraud": 1,
            "isFlaggedFraud": 1 if amount > 200000 else 0,
        })

    df = pd.DataFrame(rows).sample(frac=1).reset_index(drop=True)
    print(f"  Generated {len(df)} transactions ({df['isFraud'].sum()} fraud, {(~df['isFraud'].astype(bool)).sum()} legit)")
    return df


def load_data(filepath=None):
    """
    Loads the PaySim dataset.
    If filepath is None or file doesn't exist, generates sample data.
    """
    if filepath and os.path.exists(filepath):
        print(f"Loading real PaySim dataset from {filepath}...")
        df = pd.read_csv(filepath)
        print(f"  Loaded {len(df):,} transactions")
        # For large datasets, sample to keep it manageable
        if len(df) > 100000:
            print(f"  Sampling 100,000 transactions for analysis...")
            fraud = df[df['isFraud'] == 1]
            legit = df[df['isFraud'] == 0].sample(
                n=min(95000, len(df[df['isFraud'] == 0])),
                random_state=42
            )
            df = pd.concat([fraud, legit]).sample(frac=1).reset_index(drop=True)
    else:
        if filepath:
            print(f"File not found at {filepath}, generating sample data...")
        df = generate_sample_data()

    return df


# ─────────────────────────────────────────────────────────────
# STEP 2 — Exploratory Data Analysis
# ─────────────────────────────────────────────────────────────

def explore_data(df):
    """
    Prints key statistics about the dataset.
    This is always the first thing you do with a new dataset.
    """
    print("\n" + "="*55)
    print("DATASET OVERVIEW")
    print("="*55)
    print(f"Total transactions : {len(df):,}")
    print(f"Fraudulent         : {df['isFraud'].sum():,} ({df['isFraud'].mean()*100:.2f}%)")
    print(f"Legitimate         : {(df['isFraud']==0).sum():,}")
    print(f"Unique senders     : {df['nameOrig'].nunique():,}")
    print(f"Unique receivers   : {df['nameDest'].nunique():,}")
    print(f"Date range (steps) : {df['step'].min()} – {df['step'].max()}")

    print("\nTransaction types:")
    type_fraud = df.groupby('type')['isFraud'].agg(['count', 'sum', 'mean'])
    type_fraud.columns = ['total', 'fraud_count', 'fraud_rate']
    type_fraud['fraud_rate'] = (type_fraud['fraud_rate'] * 100).round(2)
    print(type_fraud.to_string())

    print("\nAmount statistics (fraud vs. legit):")
    print(df.groupby('isFraud')['amount'].describe().round(2).to_string())

    return df


# ─────────────────────────────────────────────────────────────
# STEP 3 — Preprocessing & Feature Engineering
# ─────────────────────────────────────────────────────────────

def preprocess(df):
    """
    Cleans and engineers features before graph construction.
    
    Key fraud signals we engineer:
    - balance_drain     : sender's balance goes to exactly 0
    - amount_ratio      : what fraction of sender's balance was sent
    - is_round_amount   : round numbers are suspicious
    - dest_is_customer  : C prefix = customer, M = merchant
    - error_orig/dest   : balance math doesn't add up (data error or intentional obfuscation)
    """
    print("\nPreprocessing data...")

    # Only TRANSFER and CASH_OUT have fraud in PaySim
    # (the other types have isFraud=0 by definition)
    df_filtered = df[df['type'].isin(['TRANSFER', 'CASH_OUT'])].copy()
    print(f"  Keeping TRANSFER + CASH_OUT: {len(df_filtered):,} transactions")

    # Balance drain — sender ends with 0 (empties account)
    df_filtered['balance_drain'] = (
        (df_filtered['newbalanceOrig'] == 0) &
        (df_filtered['oldbalanceOrg'] > 0)
    ).astype(int)

    # Amount ratio — what fraction of balance was moved
    df_filtered['amount_ratio'] = np.where(
        df_filtered['oldbalanceOrg'] > 0,
        df_filtered['amount'] / df_filtered['oldbalanceOrg'],
        0
    ).clip(0, 1)

    # Round amount flag — fraudsters often move round numbers
    df_filtered['is_round_amount'] = (
        df_filtered['amount'] % 1000 == 0
    ).astype(int)

    # Destination type — C=customer (suspicious for CASH_OUT), M=merchant
    df_filtered['dest_is_customer'] = (
        df_filtered['nameDest'].str.startswith('C')
    ).astype(int)

    # Balance error — real balance math should match
    # (suggests manipulated records if it doesn't)
    df_filtered['error_orig'] = abs(
        df_filtered['oldbalanceOrg'] -
        df_filtered['amount'] -
        df_filtered['newbalanceOrig']
    )
    df_filtered['error_dest'] = abs(
        df_filtered['oldbalanceDest'] +
        df_filtered['amount'] -
        df_filtered['newbalanceDest']
    )
    df_filtered['has_balance_error'] = (
        (df_filtered['error_orig'] > 1) |
        (df_filtered['error_dest'] > 1)
    ).astype(int)

    # Log-transform amount (right-skewed distribution)
    df_filtered['log_amount'] = np.log1p(df_filtered['amount'])

    print(f"  Fraud in filtered set: {df_filtered['isFraud'].sum()} ({df_filtered['isFraud'].mean()*100:.1f}%)")
    print(f"  Balance drain transactions: {df_filtered['balance_drain'].sum()}")
    print(f"  Round amount transactions: {df_filtered['is_round_amount'].sum()}")

    return df_filtered


# ─────────────────────────────────────────────────────────────
# STEP 4 — Build the Transaction Graph
# ─────────────────────────────────────────────────────────────

def build_graph(df):
    """
    Constructs a directed weighted graph from transactions.

    Node attributes:
      - total_sent        : total money sent by this account
      - total_received    : total money received
      - tx_count          : number of transactions
      - fraud_tx_count    : number of known fraud transactions
      - is_known_fraud    : 1 if any transaction was labeled fraud
      - account_type      : 'customer' or 'merchant'

    Edge attributes:
      - total_amount      : total money transferred on this edge
      - tx_count          : number of transactions between this pair
      - fraud_count       : how many were fraudulent
      - avg_amount        : average transaction size
      - max_amount        : largest single transaction
      - first_step / last_step : timing of first and last transaction
    """
    print("\nBuilding transaction graph...")

    G = nx.DiGraph()  # Directed — money flows from sender to receiver

    # ── Add edges (aggregate multiple transactions between same pair) ──
    edge_groups = df.groupby(['nameOrig', 'nameDest'])

    for (orig, dest), group in edge_groups:
        G.add_edge(orig, dest,
            total_amount=group['amount'].sum(),
            tx_count=len(group),
            fraud_count=group['isFraud'].sum(),
            avg_amount=group['amount'].mean(),
            max_amount=group['amount'].max(),
            first_step=group['step'].min(),
            last_step=group['step'].max(),
            weight=group['amount'].sum()  # networkx uses 'weight' for algorithms
        )

    # ── Add node attributes ──
    # Sender statistics
    sender_stats = df.groupby('nameOrig').agg(
        total_sent=('amount', 'sum'),
        sent_tx_count=('amount', 'count'),
        sent_fraud_count=('isFraud', 'sum'),
        sent_balance_drains=('balance_drain', 'sum'),
    ).to_dict(orient='index')

    # Receiver statistics
    receiver_stats = df.groupby('nameDest').agg(
        total_received=('amount', 'sum'),
        recv_tx_count=('amount', 'count'),
        recv_fraud_count=('isFraud', 'sum'),
    ).to_dict(orient='index')

    # Apply attributes to nodes
    for node in G.nodes():
        s = sender_stats.get(node, {})
        r = receiver_stats.get(node, {})

        G.nodes[node]['total_sent'] = s.get('total_sent', 0)
        G.nodes[node]['total_received'] = r.get('total_received', 0)
        G.nodes[node]['tx_count'] = s.get('sent_tx_count', 0) + r.get('recv_tx_count', 0)
        G.nodes[node]['fraud_tx_count'] = s.get('sent_fraud_count', 0) + r.get('recv_fraud_count', 0)
        G.nodes[node]['is_known_fraud'] = 1 if (
            s.get('sent_fraud_count', 0) > 0 or r.get('recv_fraud_count', 0) > 0
        ) else 0
        G.nodes[node]['account_type'] = 'merchant' if node.startswith('M') else 'customer'
        G.nodes[node]['balance_drains'] = s.get('sent_balance_drains', 0)

    print(f"  Nodes: {G.number_of_nodes():,}")
    print(f"  Edges: {G.number_of_edges():,}")
    print(f"  Known fraud nodes: {sum(1 for n, d in G.nodes(data=True) if d.get('is_known_fraud'))}")
    print(f"  Graph density: {nx.density(G):.4f}")

    return G


# ─────────────────────────────────────────────────────────────
# STEP 5 — Compute Graph Metrics
# ─────────────────────────────────────────────────────────────

def compute_graph_metrics(G):
    """
    Computes centrality metrics that reveal suspicious nodes.

    Why each metric matters for fraud:
    - in_degree_centrality  : many senders → receiving hub (aggregator / mule)
    - out_degree_centrality : many receivers → distribution hub (orchestrator)
    - betweenness_centrality: sits between clusters → money bridge / layering node
    - pagerank              : important nodes link to it → respected in the network
                              ANOMALY: high pagerank but no legitimate history

    We use the UNDIRECTED version for betweenness — it captures
    nodes that bridge otherwise separate communities.
    """
    print("\nComputing graph centrality metrics...")

    # Convert to undirected for some metrics (captures bidirectional influence)
    G_undirected = G.to_undirected()

    # Degree centrality (in and out separately — important for directed fraud)
    in_deg  = nx.in_degree_centrality(G)
    out_deg = nx.out_degree_centrality(G)

    # Betweenness — most expensive to compute, O(VE) — may take a minute on large graphs
    print("  Computing betweenness centrality (may take a moment)...")
    betweenness = nx.betweenness_centrality(G_undirected, normalized=True, weight='weight')

    # PageRank on directed graph (follows money flow direction)
    pagerank = nx.pagerank(G, alpha=0.85, weight='weight', max_iter=100)

    # Clustering coefficient (undirected) — fraud rings have HIGH clustering
    clustering = nx.clustering(G_undirected, weight='weight')

    # Package all metrics into a DataFrame
    metrics_df = pd.DataFrame({
        'node': list(G.nodes()),
        'in_degree_cent':  [in_deg.get(n, 0) for n in G.nodes()],
        'out_degree_cent': [out_deg.get(n, 0) for n in G.nodes()],
        'betweenness':     [betweenness.get(n, 0) for n in G.nodes()],
        'pagerank':        [pagerank.get(n, 0) for n in G.nodes()],
        'clustering':      [clustering.get(n, 0) for n in G.nodes()],
    })

    # Merge with node attributes from the graph
    node_attrs = pd.DataFrame([
        {
            'node': n,
            'total_sent': d.get('total_sent', 0),
            'total_received': d.get('total_received', 0),
            'tx_count': d.get('tx_count', 0),
            'fraud_tx_count': d.get('fraud_tx_count', 0),
            'is_known_fraud': d.get('is_known_fraud', 0),
            'account_type': d.get('account_type', 'customer'),
            'balance_drains': d.get('balance_drains', 0),
        }
        for n, d in G.nodes(data=True)
    ])

    metrics_df = metrics_df.merge(node_attrs, on='node')

    print(f"  Metrics computed for {len(metrics_df)} nodes")
    print(f"\nTop 5 by Betweenness Centrality:")
    top_b = metrics_df.nlargest(5, 'betweenness')[['node','betweenness','is_known_fraud','tx_count']]
    print(top_b.to_string(index=False))

    print(f"\nTop 5 by PageRank:")
    top_p = metrics_df.nlargest(5, 'pagerank')[['node','pagerank','is_known_fraud','total_received']]
    print(top_p.to_string(index=False))

    return metrics_df


# ─────────────────────────────────────────────────────────────
# STEP 6 — Community Detection
# ─────────────────────────────────────────────────────────────

def detect_communities(G):
    """
    Uses the Louvain algorithm to find transaction communities.
    
    Fraud rings appear as:
    - Small, very tight communities (high internal edge density)
    - Communities with unusually high average transaction amounts
    - Communities where ALL or MOST members are flagged as fraud
    """
    print("\nDetecting communities...")

    G_undirected = G.to_undirected()

    # Louvain community detection
    # install with: pip install python-louvain
    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G_undirected, weight='weight')
        algorithm = "Louvain"
    except ImportError:
        # Fallback to NetworkX greedy modularity
        print("  python-louvain not installed, using NetworkX greedy modularity...")
        from networkx.algorithms.community import greedy_modularity_communities
        communities_raw = greedy_modularity_communities(G_undirected, weight='weight')
        partition = {}
        for i, community in enumerate(communities_raw):
            for node in community:
                partition[node] = i
        algorithm = "Greedy Modularity"

    print(f"  Algorithm: {algorithm}")
    print(f"  Communities found: {len(set(partition.values()))}")

    # Analyze each community for fraud concentration
    community_df = pd.DataFrame([
        {'node': n, 'community': c} for n, c in partition.items()
    ])

    # Join with node fraud labels
    fraud_labels = {n: d.get('is_known_fraud', 0) for n, d in G.nodes(data=True)}
    community_df['is_fraud'] = community_df['node'].map(fraud_labels)

    community_stats = community_df.groupby('community').agg(
        size=('node', 'count'),
        fraud_nodes=('is_fraud', 'sum'),
    )
    community_stats['fraud_rate'] = (
        community_stats['fraud_nodes'] / community_stats['size']
    ).round(3)
    community_stats = community_stats.sort_values('fraud_rate', ascending=False)

    print(f"\nTop 5 communities by fraud rate:")
    print(community_stats.head().to_string())

    return partition, community_stats


# ─────────────────────────────────────────────────────────────
# STEP 7 — Visualize the Graph
# ─────────────────────────────────────────────────────────────

def visualize_graph(G, partition, metrics_df, max_nodes=80):
    """
    Visualizes a subgraph focusing on the most suspicious nodes.
    
    Visual encoding:
    - Red nodes        = known fraud accounts
    - Orange nodes     = high betweenness (bridge/mule candidates)
    - Blue nodes       = legitimate accounts
    - Node SIZE        = PageRank (more influential = bigger)
    - Edge color       = fraud transaction (red) vs. clean (gray)
    - Edge thickness   = transaction volume
    """
    print(f"\nVisualizing graph (top {max_nodes} nodes by suspicion score)...")

    # Select most interesting nodes: known fraud + high betweenness
    fraud_nodes = [n for n, d in G.nodes(data=True) if d.get('is_known_fraud')]
    high_bet = metrics_df.nlargest(20, 'betweenness')['node'].tolist()
    interesting = list(set(fraud_nodes[:40] + high_bet))[:max_nodes]

    subgraph = G.subgraph(interesting)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor('#0a0e17')

    # ── Left: Community view ──
    ax1 = axes[0]
    ax1.set_facecolor('#0a0e17')
    ax1.set_title("Transaction Communities", color='#94a3b8',
                  fontsize=13, pad=12, fontfamily='monospace')

    pos = nx.spring_layout(subgraph, seed=42, k=2.5)

    community_colors = plt.cm.tab20.colors
    node_colors_comm = [
        community_colors[partition.get(n, 0) % len(community_colors)]
        for n in subgraph.nodes()
    ]
    node_sizes = [
        max(100, metrics_df[metrics_df['node'] == n]['pagerank'].values[0] * 8000)
        if n in metrics_df['node'].values else 100
        for n in subgraph.nodes()
    ]

    nx.draw_networkx_nodes(subgraph, pos, ax=ax1,
        node_color=node_colors_comm, node_size=node_sizes, alpha=0.85)
    nx.draw_networkx_edges(subgraph, pos, ax=ax1,
        edge_color='#1e3a5f', arrows=True, arrowsize=8,
        width=0.8, alpha=0.5, connectionstyle='arc3,rad=0.1')
    nx.draw_networkx_labels(subgraph, pos, ax=ax1,
        font_size=5, font_color='#94a3b8')

    ax1.axis('off')
    ax1.text(0.01, 0.01, f"{subgraph.number_of_nodes()} nodes · {subgraph.number_of_edges()} edges",
             transform=ax1.transAxes, color='#334155', fontsize=8, fontfamily='monospace')

    # ── Right: Fraud highlight view ──
    ax2 = axes[1]
    ax2.set_facecolor('#0a0e17')
    ax2.set_title("Fraud Node Detection", color='#94a3b8',
                  fontsize=13, pad=12, fontfamily='monospace')

    def node_color_fraud(n):
        is_fraud = G.nodes[n].get('is_known_fraud', 0)
        bet_val  = metrics_df[metrics_df['node'] == n]['betweenness'].values
        bet      = bet_val[0] if len(bet_val) else 0
        if is_fraud:
            return '#ef4444'          # Red — confirmed fraud
        elif bet > 0.05:
            return '#f59e0b'          # Orange — high betweenness suspicious
        else:
            return '#3b82f6'          # Blue — appears legitimate

    node_colors_fraud = [node_color_fraud(n) for n in subgraph.nodes()]

    # Edge colors based on whether they involve fraud
    edge_colors = []
    edge_widths = []
    for u, v, d in subgraph.edges(data=True):
        if d.get('fraud_count', 0) > 0:
            edge_colors.append('#ef4444')
            edge_widths.append(1.5)
        else:
            edge_colors.append('#1e3a5f')
            edge_widths.append(0.6)

    nx.draw_networkx_nodes(subgraph, pos, ax=ax2,
        node_color=node_colors_fraud, node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_edges(subgraph, pos, ax=ax2,
        edge_color=edge_colors, width=edge_widths,
        arrows=True, arrowsize=8, alpha=0.6,
        connectionstyle='arc3,rad=0.1')
    nx.draw_networkx_labels(subgraph, pos, ax=ax2,
        font_size=5, font_color='#cbd5e1')

    # Legend
    legend_elements = [
        mpatches.Patch(color='#ef4444', label='Confirmed fraud'),
        mpatches.Patch(color='#f59e0b', label='High betweenness (suspicious)'),
        mpatches.Patch(color='#3b82f6', label='Legitimate'),
    ]
    ax2.legend(handles=legend_elements, loc='lower right',
               facecolor='#0d1520', edgecolor='#1e3a5f',
               labelcolor='#94a3b8', fontsize=8)
    ax2.axis('off')

    plt.tight_layout()
    plt.savefig('fraud_graph_visualization.png', dpi=150,
                bbox_inches='tight', facecolor='#0a0e17')
    print("  Saved: fraud_graph_visualization.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# MAIN — Run the full pipeline
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Change this path to your real PaySim CSV if you have it ──
    PAYSIM_PATH = "PS_20174392719_1491204439457_log.csv"

    # 1. Load data
    df_raw = load_data(filepath=PAYSIM_PATH)

    # 2. Explore
    explore_data(df_raw)

    # 3. Preprocess
    df = preprocess(df_raw)

    # 4. Build graph
    G = build_graph(df)

    # 5. Compute metrics
    metrics_df = compute_graph_metrics(G)

    # 6. Detect communities
    partition, community_stats = detect_communities(G)

    # 7. Visualize
    visualize_graph(G, partition, metrics_df)

    # Save outputs for Part 2
    metrics_df.to_csv("graph_metrics.csv", index=False)
    df.to_csv("preprocessed_transactions.csv", index=False)
    print("\nSaved: graph_metrics.csv, preprocessed_transactions.csv")
    print("\nRun 02_anomaly_and_ml.py next →")
