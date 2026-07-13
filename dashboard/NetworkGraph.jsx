import { useState, useEffect, useRef, useCallback, useMemo } from "react";

// ── Dataset definitions ──────────────────────────────────────────────────────

const DATASETS = {
  "Social Network": {
    description: "Friend connections in a university social network",
    nodes: [
      { id: "Alice", group: 0, role: "Student" },
      { id: "Bob", group: 0, role: "Student" },
      { id: "Carol", group: 0, role: "Student" },
      { id: "Dave", group: 0, role: "Student" },
      { id: "Eve", group: 1, role: "Professor" },
      { id: "Frank", group: 1, role: "Professor" },
      { id: "Grace", group: 1, role: "Professor" },
      { id: "Henry", group: 2, role: "Staff" },
      { id: "Ivy", group: 2, role: "Staff" },
      { id: "Jack", group: 0, role: "Student" },
      { id: "Kate", group: 0, role: "Student" },
      { id: "Liam", group: 3, role: "Alumni" },
      { id: "Mia", group: 3, role: "Alumni" },
      { id: "Noah", group: 1, role: "Professor" },
      { id: "Olivia", group: 2, role: "Staff" },
      { id: "Paul", group: 3, role: "Alumni" },
      { id: "Quinn", group: 0, role: "Student" },
      { id: "Rose", group: 1, role: "Professor" },
      { id: "Sam", group: 2, role: "Staff" },
      { id: "Tina", group: 3, role: "Alumni" },
    ],
    edges: [
      { source: "Alice", target: "Bob", weight: 3 },
      { source: "Alice", target: "Carol", weight: 2 },
      { source: "Alice", target: "Eve", weight: 4 },
      { source: "Bob", target: "Dave", weight: 2 },
      { source: "Bob", target: "Frank", weight: 3 },
      { source: "Carol", target: "Dave", weight: 1 },
      { source: "Carol", target: "Grace", weight: 2 },
      { source: "Dave", target: "Jack", weight: 2 },
      { source: "Eve", target: "Frank", weight: 5 },
      { source: "Eve", target: "Noah", weight: 4 },
      { source: "Eve", target: "Rose", weight: 3 },
      { source: "Frank", target: "Grace", weight: 3 },
      { source: "Frank", target: "Henry", weight: 2 },
      { source: "Grace", target: "Noah", weight: 2 },
      { source: "Henry", target: "Ivy", weight: 4 },
      { source: "Henry", target: "Olivia", weight: 3 },
      { source: "Ivy", target: "Sam", weight: 2 },
      { source: "Jack", target: "Kate", weight: 3 },
      { source: "Jack", target: "Quinn", weight: 2 },
      { source: "Kate", target: "Liam", weight: 2 },
      { source: "Liam", target: "Mia", weight: 3 },
      { source: "Liam", target: "Paul", weight: 2 },
      { source: "Mia", target: "Tina", weight: 2 },
      { source: "Noah", target: "Rose", weight: 3 },
      { source: "Olivia", target: "Sam", weight: 2 },
      { source: "Paul", target: "Tina", weight: 3 },
      { source: "Quinn", target: "Rose", weight: 1 },
      { source: "Sam", target: "Tina", weight: 2 },
      { source: "Alice", target: "Liam", weight: 1 },
      { source: "Bob", target: "Mia", weight: 1 },
    ],
  },
  "Tech Influence": {
    description: "Influence graph between major tech companies and projects",
    nodes: [
      { id: "Google", group: 0, role: "Corp" },
      { id: "Meta", group: 0, role: "Corp" },
      { id: "Apple", group: 0, role: "Corp" },
      { id: "Microsoft", group: 0, role: "Corp" },
      { id: "Amazon", group: 0, role: "Corp" },
      { id: "React", group: 1, role: "Framework" },
      { id: "Angular", group: 1, role: "Framework" },
      { id: "Vue", group: 1, role: "Framework" },
      { id: "TensorFlow", group: 2, role: "ML" },
      { id: "PyTorch", group: 2, role: "ML" },
      { id: "JAX", group: 2, role: "ML" },
      { id: "Kubernetes", group: 3, role: "Infra" },
      { id: "Docker", group: 3, role: "Infra" },
      { id: "Linux", group: 3, role: "Infra" },
      { id: "TypeScript", group: 1, role: "Framework" },
      { id: "Python", group: 1, role: "Framework" },
    ],
    edges: [
      { source: "Google", target: "TensorFlow", weight: 5 },
      { source: "Google", target: "Angular", weight: 4 },
      { source: "Google", target: "Kubernetes", weight: 5 },
      { source: "Google", target: "JAX", weight: 4 },
      { source: "Meta", target: "React", weight: 5 },
      { source: "Meta", target: "PyTorch", weight: 5 },
      { source: "Microsoft", target: "TypeScript", weight: 5 },
      { source: "Microsoft", target: "Angular", weight: 2 },
      { source: "Amazon", target: "Kubernetes", weight: 4 },
      { source: "Amazon", target: "Docker", weight: 3 },
      { source: "React", target: "TypeScript", weight: 4 },
      { source: "Angular", target: "TypeScript", weight: 5 },
      { source: "Vue", target: "TypeScript", weight: 3 },
      { source: "TensorFlow", target: "Python", weight: 5 },
      { source: "PyTorch", target: "Python", weight: 5 },
      { source: "JAX", target: "Python", weight: 4 },
      { source: "Kubernetes", target: "Docker", weight: 5 },
      { source: "Kubernetes", target: "Linux", weight: 4 },
      { source: "Docker", target: "Linux", weight: 4 },
      { source: "Apple", target: "React", weight: 2 },
      { source: "Apple", target: "Python", weight: 2 },
      { source: "TensorFlow", target: "JAX", weight: 3 },
      { source: "React", target: "Vue", weight: 2 },
    ],
  },
  "Research Citations": {
    description: "Citation network between research papers in AI",
    nodes: [
      { id: "Attention", group: 0, role: "Paper" },
      { id: "BERT", group: 0, role: "Paper" },
      { id: "GPT", group: 0, role: "Paper" },
      { id: "ResNet", group: 1, role: "Paper" },
      { id: "VGG", group: 1, role: "Paper" },
      { id: "AlexNet", group: 1, role: "Paper" },
      { id: "GAN", group: 2, role: "Paper" },
      { id: "VAE", group: 2, role: "Paper" },
      { id: "Diffusion", group: 2, role: "Paper" },
      { id: "RL-basics", group: 3, role: "Paper" },
      { id: "AlphaGo", group: 3, role: "Paper" },
      { id: "PPO", group: 3, role: "Paper" },
      { id: "Word2Vec", group: 0, role: "Paper" },
      { id: "GNN", group: 2, role: "Paper" },
      { id: "Dropout", group: 1, role: "Paper" },
    ],
    edges: [
      { source: "BERT", target: "Attention", weight: 5 },
      { source: "GPT", target: "Attention", weight: 5 },
      { source: "BERT", target: "Word2Vec", weight: 3 },
      { source: "GPT", target: "Word2Vec", weight: 2 },
      { source: "ResNet", target: "VGG", weight: 3 },
      { source: "ResNet", target: "AlexNet", weight: 4 },
      { source: "VGG", target: "AlexNet", weight: 4 },
      { source: "VGG", target: "Dropout", weight: 3 },
      { source: "ResNet", target: "Dropout", weight: 3 },
      { source: "GAN", target: "VAE", weight: 2 },
      { source: "Diffusion", target: "GAN", weight: 3 },
      { source: "Diffusion", target: "VAE", weight: 3 },
      { source: "AlphaGo", target: "RL-basics", weight: 4 },
      { source: "PPO", target: "RL-basics", weight: 4 },
      { source: "AlphaGo", target: "ResNet", weight: 3 },
      { source: "GNN", target: "Attention", weight: 3 },
      { source: "GNN", target: "GAN", weight: 2 },
      { source: "BERT", target: "GPT", weight: 3 },
      { source: "PPO", target: "AlphaGo", weight: 2 },
      { source: "Attention", target: "Word2Vec", weight: 2 },
    ],
  },
};

// ── Community detection (Louvain-inspired greedy modularity) ─────────────────

function detectCommunities(nodes, edges) {
  const adj = {};
  nodes.forEach(n => { adj[n.id] = []; });
  edges.forEach(e => {
    adj[e.source]?.push({ to: e.target, w: e.weight || 1 });
    adj[e.target]?.push({ to: e.source, w: e.weight || 1 });
  });

  // Initialize each node in its own community
  const community = {};
  nodes.forEach((n, i) => { community[n.id] = i; });

  // Simple greedy: merge nodes into the community of their most-connected neighbor
  for (let pass = 0; pass < 3; pass++) {
    nodes.forEach(n => {
      const neighborCounts = {};
      (adj[n.id] || []).forEach(({ to, w }) => {
        const c = community[to];
        neighborCounts[c] = (neighborCounts[c] || 0) + w;
      });
      if (Object.keys(neighborCounts).length > 0) {
        const best = Object.entries(neighborCounts).sort((a, b) => b[1] - a[1])[0][0];
        community[n.id] = parseInt(best);
      }
    });
  }

  // Normalize community IDs to 0-based
  const unique = [...new Set(Object.values(community))];
  const remap = {};
  unique.forEach((c, i) => { remap[c] = i; });
  Object.keys(community).forEach(k => { community[k] = remap[community[k]]; });
  return community;
}

// ── Graph metrics ─────────────────────────────────────────────────────────────

function computeMetrics(nodes, edges) {
  const adj = {};
  const weightedDeg = {};
  nodes.forEach(n => { adj[n.id] = []; weightedDeg[n.id] = 0; });
  edges.forEach(e => {
    adj[e.source]?.push(e.target);
    adj[e.target]?.push(e.source);
    weightedDeg[e.source] = (weightedDeg[e.source] || 0) + (e.weight || 1);
    weightedDeg[e.target] = (weightedDeg[e.target] || 0) + (e.weight || 1);
  });

  const n = nodes.length;

  // Degree centrality
  const degreeCent = {};
  nodes.forEach(node => {
    degreeCent[node.id] = (adj[node.id]?.length || 0) / (n - 1);
  });

  // Betweenness centrality (BFS-based)
  const betweenness = {};
  nodes.forEach(n => { betweenness[n.id] = 0; });

  nodes.forEach(s => {
    const stack = [];
    const pred = {};
    const sigma = {};
    const dist = {};
    nodes.forEach(n => { pred[n.id] = []; sigma[n.id] = 0; dist[n.id] = -1; });
    sigma[s.id] = 1;
    dist[s.id] = 0;
    const queue = [s.id];
    while (queue.length > 0) {
      const v = queue.shift();
      stack.push(v);
      (adj[v] || []).forEach(w => {
        if (dist[w] < 0) { queue.push(w); dist[w] = dist[v] + 1; }
        if (dist[w] === dist[v] + 1) { sigma[w] += sigma[v]; pred[w].push(v); }
      });
    }
    const delta = {};
    nodes.forEach(n => { delta[n.id] = 0; });
    while (stack.length > 0) {
      const w = stack.pop();
      pred[w].forEach(v => {
        delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w]);
      });
      if (w !== s.id) betweenness[w] += delta[w];
    }
  });

  // Normalize betweenness
  const maxB = Math.max(...Object.values(betweenness), 1);
  nodes.forEach(n => { betweenness[n.id] = betweenness[n.id] / maxB; });

  // Clustering coefficient
  const clustering = {};
  nodes.forEach(node => {
    const neighbors = adj[node.id] || [];
    const k = neighbors.length;
    if (k < 2) { clustering[node.id] = 0; return; }
    let triangles = 0;
    for (let i = 0; i < neighbors.length; i++) {
      for (let j = i + 1; j < neighbors.length; j++) {
        if ((adj[neighbors[i]] || []).includes(neighbors[j])) triangles++;
      }
    }
    clustering[node.id] = (2 * triangles) / (k * (k - 1));
  });

  // PageRank (simplified power iteration)
  const pagerank = {};
  nodes.forEach(n => { pagerank[n.id] = 1 / nodes.length; });
  const d = 0.85;
  for (let iter = 0; iter < 20; iter++) {
    const newPR = {};
    nodes.forEach(n => { newPR[n.id] = (1 - d) / nodes.length; });
    nodes.forEach(node => {
      const outDeg = (adj[node.id] || []).length;
      if (outDeg > 0) {
        (adj[node.id] || []).forEach(neighbor => {
          newPR[neighbor] += d * pagerank[node.id] / outDeg;
        });
      }
    });
    nodes.forEach(n => { pagerank[n.id] = newPR[n.id]; });
  }
  const maxPR = Math.max(...Object.values(pagerank), 0.001);
  nodes.forEach(n => { pagerank[n.id] = pagerank[n.id] / maxPR; });

  return { degreeCent, betweenness, clustering, pagerank, weightedDeg };
}

// ── Color palette per community ───────────────────────────────────────────────

const COMMUNITY_COLORS = [
  "#3b82f6", "#22c55e", "#f59e0b", "#ef4444",
  "#a78bfa", "#06b6d4", "#f97316", "#ec4899",
];

const ROLE_ICONS = {
  Student: "👤", Professor: "🎓", Staff: "🏢", Alumni: "⭐",
  Corp: "🏭", Framework: "⚙️", ML: "🧠", Infra: "🖥️",
  Paper: "📄",
};

// ── D3 Force Simulation hook ──────────────────────────────────────────────────

function useForceSimulation(nodes, edges, width, height) {
  const [positions, setPositions] = useState({});
  const simRef = useRef(null);

  useEffect(() => {
    if (!nodes.length || !width || !height) return;

    // Deep copy for D3 mutation
    const simNodes = nodes.map(n => ({ ...n, x: width / 2 + (Math.random() - 0.5) * 100, y: height / 2 + (Math.random() - 0.5) * 100 }));
    const nodeById = {};
    simNodes.forEach(n => { nodeById[n.id] = n; });
    const simEdges = edges.map(e => ({ source: nodeById[e.source], target: nodeById[e.target], weight: e.weight || 1 })).filter(e => e.source && e.target);

    // Manual force simulation (no D3 dependency — pure JS)
    const ITERATIONS = 200;
    const k = Math.sqrt((width * height) / simNodes.length);

    for (let iter = 0; iter < ITERATIONS; iter++) {
      const cooling = 1 - iter / ITERATIONS;
      const temp = k * cooling * 0.5;

      // Repulsion between all node pairs
      for (let i = 0; i < simNodes.length; i++) {
        simNodes[i].fx = 0; simNodes[i].fy = 0;
        for (let j = 0; j < simNodes.length; j++) {
          if (i === j) continue;
          const dx = simNodes[i].x - simNodes[j].x;
          const dy = simNodes[i].y - simNodes[j].y;
          const dist = Math.sqrt(dx * dx + dy * dy) || 0.01;
          const repulse = (k * k) / dist;
          simNodes[i].fx += (dx / dist) * repulse;
          simNodes[i].fy += (dy / dist) * repulse;
        }
      }

      // Attraction along edges
      simEdges.forEach(({ source: s, target: t, weight }) => {
        const dx = t.x - s.x;
        const dy = t.y - s.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 0.01;
        const attract = (dist * dist) / (k * (3 / weight));
        const fx = (dx / dist) * attract;
        const fy = (dy / dist) * attract;
        s.fx += fx; s.fy += fy;
        t.fx -= fx; t.fy -= fy;
      });

      // Center gravity
      simNodes.forEach(n => {
        n.fx += (width / 2 - n.x) * 0.01;
        n.fy += (height / 2 - n.y) * 0.01;
      });

      // Apply forces with temperature cooling
      simNodes.forEach(n => {
        const mag = Math.sqrt(n.fx * n.fx + n.fy * n.fy) || 1;
        n.x += (n.fx / mag) * Math.min(mag, temp);
        n.y += (n.fy / mag) * Math.min(mag, temp);
        // Clamp to bounds
        n.x = Math.max(40, Math.min(width - 40, n.x));
        n.y = Math.max(40, Math.min(height - 40, n.y));
      });
    }

    const pos = {};
    simNodes.forEach(n => { pos[n.id] = { x: n.x, y: n.y }; });
    setPositions(pos);
  }, [nodes, edges, width, height]);

  return positions;
}

// ── Main Component ────────────────────────────────────────────────────────────

export default function NetworkGraph() {
  const [datasetKey, setDatasetKey] = useState("Social Network");
  const [selectedNode, setSelectedNode] = useState(null);
  const [hoveredNode, setHoveredNode] = useState(null);
  const [metricMode, setMetricMode] = useState("community");
  const [showLabels, setShowLabels] = useState(true);
  const [filterCommunity, setFilterCommunity] = useState(null);
  const svgRef = useRef(null);
  const [svgSize, setSvgSize] = useState({ w: 680, h: 440 });

  useEffect(() => {
    const obs = new ResizeObserver(entries => {
      const { width } = entries[0].contentRect;
      setSvgSize({ w: Math.max(width, 320), h: Math.min(Math.max(width * 0.65, 300), 480) });
    });
    if (svgRef.current) obs.observe(svgRef.current);
    return () => obs.disconnect();
  }, []);

  const dataset = DATASETS[datasetKey];
  const { nodes, edges } = dataset;

  const communities = useMemo(() => detectCommunities(nodes, edges), [nodes, edges]);
  const metrics = useMemo(() => computeMetrics(nodes, edges), [nodes, edges]);
  const positions = useForceSimulation(nodes, edges, svgSize.w, svgSize.h);

  const communityList = [...new Set(Object.values(communities))].sort();
  const communityNames = useMemo(() => {
    const groups = {};
    nodes.forEach(n => {
      const c = communities[n.id];
      if (!groups[c]) groups[c] = [];
      groups[c].push(n.id);
    });
    return groups;
  }, [nodes, communities]);

  const getNodeColor = useCallback((nodeId) => {
    if (metricMode === "community") return COMMUNITY_COLORS[communities[nodeId] % COMMUNITY_COLORS.length];
    if (metricMode === "pagerank") {
      const v = metrics.pagerank[nodeId] || 0;
      const r = Math.floor(30 + v * 200);
      return `rgb(${r}, ${Math.floor(80 + v * 100)}, 255)`;
    }
    if (metricMode === "betweenness") {
      const v = metrics.betweenness[nodeId] || 0;
      return `hsl(${120 - v * 120}, 80%, ${40 + v * 20}%)`;
    }
    if (metricMode === "degree") {
      const v = metrics.degreeCent[nodeId] || 0;
      return `hsl(${200 + v * 60}, 70%, ${35 + v * 25}%)`;
    }
    return "#64748b";
  }, [metricMode, communities, metrics]);

  const getNodeRadius = useCallback((nodeId) => {
    const base = 10;
    if (metricMode === "pagerank") return base + (metrics.pagerank[nodeId] || 0) * 14;
    if (metricMode === "betweenness") return base + (metrics.betweenness[nodeId] || 0) * 14;
    if (metricMode === "degree") return base + (metrics.degreeCent[nodeId] || 0) * 14;
    return base + (metrics.degreeCent[nodeId] || 0) * 10;
  }, [metricMode, metrics]);

  const isVisible = useCallback((nodeId) => {
    if (!filterCommunity && filterCommunity !== 0) return true;
    return communities[nodeId] === filterCommunity;
  }, [filterCommunity, communities]);

  const isEdgeVisible = useCallback((edge) => {
    if (!filterCommunity && filterCommunity !== 0) return true;
    return communities[edge.source] === filterCommunity || communities[edge.target] === filterCommunity;
  }, [filterCommunity, communities]);

  const selectedMetrics = selectedNode ? {
    degree: ((metrics.degreeCent[selectedNode] || 0) * 100).toFixed(1),
    betweenness: ((metrics.betweenness[selectedNode] || 0) * 100).toFixed(1),
    pagerank: ((metrics.pagerank[selectedNode] || 0) * 100).toFixed(1),
    clustering: ((metrics.clustering[selectedNode] || 0) * 100).toFixed(1),
    community: communities[selectedNode],
    connections: edges.filter(e => e.source === selectedNode || e.target === selectedNode).length,
    neighbors: edges.filter(e => e.source === selectedNode || e.target === selectedNode).map(e => e.source === selectedNode ? e.target : e.source),
  } : null;

  const topNodes = useMemo(() => {
    return [...nodes].sort((a, b) => (metrics.pagerank[b.id] || 0) - (metrics.pagerank[a.id] || 0)).slice(0, 5);
  }, [nodes, metrics]);

  const s = {
    wrap: { background: "#080c14", minHeight: "100vh", fontFamily: "'DM Mono', 'Fira Code', monospace", color: "#cbd5e1" },
    header: { padding: "14px 20px", borderBottom: "1px solid #1a2535", display: "flex", alignItems: "center", justifyContent: "space-between", background: "#0b1120" },
    title: { fontSize: "13px", color: "#94a3b8", letterSpacing: "0.2em", textTransform: "uppercase" },
    dsBtn: (active) => ({ padding: "5px 12px", fontSize: "11px", fontFamily: "inherit", border: `1px solid ${active ? "#3b82f6" : "#1a2535"}`, borderRadius: "3px", background: active ? "#1d3461" : "transparent", color: active ? "#93c5fd" : "#475569", cursor: "pointer", letterSpacing: "0.05em" }),
    body: { display: "grid", gridTemplateColumns: "1fr 240px", height: "calc(100vh - 49px)" },
    graphArea: { position: "relative", overflow: "hidden" },
    sidebar: { borderLeft: "1px solid #1a2535", background: "#0b1120", overflowY: "auto", padding: "16px" },
    sectionHead: { fontSize: "10px", color: "#334155", letterSpacing: "0.15em", textTransform: "uppercase", marginBottom: "10px", paddingBottom: "4px", borderBottom: "1px solid #1a2535" },
    metricRow: { display: "flex", justifyContent: "space-between", alignItems: "center", padding: "5px 0", fontSize: "12px" },
    metricLabel: { color: "#475569" },
    metricVal: { color: "#94a3b8", fontFamily: "'DM Mono', monospace" },
    bar: (pct, color) => ({ height: "3px", width: "100%", background: "#1a2535", borderRadius: "2px", marginBottom: "8px", position: "relative", overflow: "hidden", after: {} }),
    toolRow: { display: "flex", gap: "4px", padding: "10px 14px", borderBottom: "1px solid #1a2535", flexWrap: "wrap", background: "#0b1120" },
    toolBtn: (active) => ({ padding: "4px 10px", fontSize: "10px", fontFamily: "inherit", border: `1px solid ${active ? "#22c55e" : "#1a2535"}`, borderRadius: "3px", background: active ? "#14532d" : "transparent", color: active ? "#4ade80" : "#475569", cursor: "pointer", letterSpacing: "0.08em" }),
    nodeCard: { background: "#0f1c2e", border: "1px solid #1a2535", borderRadius: "6px", padding: "12px", marginBottom: "12px" },
    communityPill: (c) => ({ display: "inline-block", padding: "2px 8px", borderRadius: "3px", fontSize: "10px", background: COMMUNITY_COLORS[c % COMMUNITY_COLORS.length] + "22", color: COMMUNITY_COLORS[c % COMMUNITY_COLORS.length], border: `1px solid ${COMMUNITY_COLORS[c % COMMUNITY_COLORS.length]}44`, letterSpacing: "0.05em" }),
    statCard: { background: "#0f1c2e", border: "1px solid #1a2535", borderRadius: "4px", padding: "8px 10px", marginBottom: "6px" },
  };

  return (
    <div style={s.wrap}>
      <h2 className="sr-only">Network Graph Analysis — force-directed visualization with community detection and centrality metrics</h2>

      {/* Header */}
      <div style={s.header}>
        <div style={s.title}>⬡ Graph Lab</div>
        <div style={{ display: "flex", gap: "6px" }}>
          {Object.keys(DATASETS).map(k => (
            <button key={k} style={s.dsBtn(k === datasetKey)} onClick={() => { setDatasetKey(k); setSelectedNode(null); setFilterCommunity(null); }}>{k}</button>
          ))}
        </div>
      </div>

      {/* Toolbar */}
      <div style={s.toolRow}>
        <span style={{ fontSize: "10px", color: "#334155", letterSpacing: "0.1em", marginRight: "4px", alignSelf: "center" }}>COLOR BY</span>
        {["community", "pagerank", "betweenness", "degree"].map(m => (
          <button key={m} style={s.toolBtn(m === metricMode)} onClick={() => setMetricMode(m)}>{m}</button>
        ))}
        <span style={{ width: "1px", background: "#1a2535", margin: "0 4px" }} />
        <button style={s.toolBtn(showLabels)} onClick={() => setShowLabels(l => !l)}>labels</button>
        <button style={s.toolBtn(false)} onClick={() => setFilterCommunity(null)}>show all</button>
        {communityList.map(c => (
          <button key={c} style={{ ...s.toolBtn(filterCommunity === c), borderColor: COMMUNITY_COLORS[c % COMMUNITY_COLORS.length] + "66", color: filterCommunity === c ? COMMUNITY_COLORS[c % COMMUNITY_COLORS.length] : "#475569", background: filterCommunity === c ? COMMUNITY_COLORS[c % COMMUNITY_COLORS.length] + "22" : "transparent" }} onClick={() => setFilterCommunity(filterCommunity === c ? null : c)}>C{c + 1}</button>
        ))}
        <span style={{ marginLeft: "auto", fontSize: "10px", color: "#334155" }}>{nodes.length} nodes · {edges.length} edges · {communityList.length} communities</span>
      </div>

      <div style={s.body}>
        {/* Graph SVG */}
        <div style={s.graphArea} ref={svgRef}>
          <svg width={svgSize.w} height={svgSize.h} style={{ display: "block" }}>
            <defs>
              <marker id="arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                <path d="M0,0 L0,6 L6,3 z" fill="#1e3a5f" />
              </marker>
              {nodes.map(n => (
                <radialGradient key={`grad-${n.id}`} id={`grad-${n.id}`} cx="40%" cy="35%" r="65%">
                  <stop offset="0%" stopColor={getNodeColor(n.id)} stopOpacity="1" />
                  <stop offset="100%" stopColor={getNodeColor(n.id)} stopOpacity="0.6" />
                </radialGradient>
              ))}
            </defs>

            {/* Grid dots */}
            {Array.from({ length: 12 }, (_, i) =>
              Array.from({ length: 8 }, (_, j) => (
                <circle key={`g${i}${j}`} cx={i * (svgSize.w / 11)} cy={j * (svgSize.h / 7)} r={0.8} fill="#1a2535" />
              ))
            )}

            {/* Edges */}
            {edges.map((edge, i) => {
              const sp = positions[edge.source];
              const tp = positions[edge.target];
              if (!sp || !tp) return null;
              const visible = isEdgeVisible(edge);
              const highlighted = selectedNode && (edge.source === selectedNode || edge.target === selectedNode);
              const opacity = visible ? (highlighted ? 0.9 : selectedNode ? 0.08 : 0.35) : 0.04;
              const color = highlighted ? "#3b82f6" : "#1e3a5f";
              const strokeW = highlighted ? 2 : (edge.weight || 1) * 0.5;
              return (
                <line key={i} x1={sp.x} y1={sp.y} x2={tp.x} y2={tp.y}
                  stroke={color} strokeWidth={strokeW} strokeOpacity={opacity}
                  strokeLinecap="round"
                />
              );
            })}

            {/* Nodes */}
            {nodes.map(node => {
              const pos = positions[node.id];
              if (!pos) return null;
              const r = getNodeRadius(node.id);
              const color = getNodeColor(node.id);
              const visible = isVisible(node.id);
              const isSelected = selectedNode === node.id;
              const isHovered = hoveredNode === node.id;
              const opacity = visible ? 1 : 0.15;

              return (
                <g key={node.id} transform={`translate(${pos.x},${pos.y})`} opacity={opacity}
                  style={{ cursor: "pointer" }}
                  onClick={() => setSelectedNode(selectedNode === node.id ? null : node.id)}
                  onMouseEnter={() => setHoveredNode(node.id)}
                  onMouseLeave={() => setHoveredNode(null)}
                >
                  {isSelected && <circle r={r + 8} fill="none" stroke={color} strokeWidth={1.5} opacity={0.4} strokeDasharray="4 3" />}
                  {isHovered && !isSelected && <circle r={r + 5} fill={color} opacity={0.12} />}
                  <circle r={r} fill={`url(#grad-${node.id})`} stroke={color} strokeWidth={isSelected ? 2 : 1} opacity={0.92} />
                  <circle r={r * 0.35} fill="white" opacity={0.18} cx={-r * 0.25} cy={-r * 0.3} />
                  {showLabels && (
                    <text y={r + 12} textAnchor="middle" fontSize={10} fill="#64748b" fontFamily="'DM Mono', monospace" style={{ pointerEvents: "none", userSelect: "none" }}>
                      {node.id}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Hover tooltip */}
            {hoveredNode && positions[hoveredNode] && !selectedNode && (() => {
              const pos = positions[hoveredNode];
              const node = nodes.find(n => n.id === hoveredNode);
              const color = getNodeColor(hoveredNode);
              const tx = pos.x + 14;
              const ty = pos.y - 10;
              return (
                <g>
                  <rect x={tx} y={ty - 14} width={130} height={58} rx={4} fill="#0b1120" stroke={color} strokeWidth={0.8} opacity={0.95} />
                  <text x={tx + 8} y={ty + 2} fontSize={11} fill={color} fontFamily="'DM Mono', monospace" fontWeight="600">{hoveredNode}</text>
                  <text x={tx + 8} y={ty + 16} fontSize={9} fill="#475569" fontFamily="'DM Mono', monospace">{node?.role} · C{(communities[hoveredNode] ?? 0) + 1}</text>
                  <text x={tx + 8} y={ty + 30} fontSize={9} fill="#334155" fontFamily="'DM Mono', monospace">PR: {((metrics.pagerank[hoveredNode] || 0) * 100).toFixed(1)}  BW: {((metrics.betweenness[hoveredNode] || 0) * 100).toFixed(1)}</text>
                </g>
              );
            })()}
          </svg>

          {/* Dataset description */}
          <div style={{ position: "absolute", bottom: 12, left: 14, fontSize: "10px", color: "#1e3a5f", letterSpacing: "0.06em" }}>
            {dataset.description}
          </div>
        </div>

        {/* Sidebar */}
        <div style={s.sidebar}>
          {/* Selected node panel */}
          {selectedNode && selectedMetrics ? (
            <>
              <div style={s.sectionHead}>Selected Node</div>
              <div style={s.nodeCard}>
                <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "10px" }}>
                  <div style={{ width: 28, height: 28, borderRadius: "50%", background: getNodeColor(selectedNode) + "33", border: `1.5px solid ${getNodeColor(selectedNode)}`, display: "flex", alignItems: "center", justifyContent: "center", fontSize: "13px" }}>
                    {ROLE_ICONS[nodes.find(n => n.id === selectedNode)?.role] || "●"}
                  </div>
                  <div>
                    <div style={{ fontSize: "13px", color: "#e2e8f0", fontWeight: 600 }}>{selectedNode}</div>
                    <div style={{ fontSize: "10px", color: "#475569" }}>{nodes.find(n => n.id === selectedNode)?.role}</div>
                  </div>
                </div>
                <span style={s.communityPill(selectedMetrics.community)}>Community {selectedMetrics.community + 1}</span>
                <div style={{ marginTop: "12px" }}>
                  {[
                    ["PageRank", selectedMetrics.pagerank, "#3b82f6"],
                    ["Betweenness", selectedMetrics.betweenness, "#22c55e"],
                    ["Degree Cent.", selectedMetrics.degree, "#f59e0b"],
                    ["Clustering", selectedMetrics.clustering, "#a78bfa"],
                  ].map(([label, val, color]) => (
                    <div key={label}>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "11px", marginBottom: "3px" }}>
                        <span style={{ color: "#475569" }}>{label}</span>
                        <span style={{ color }}>{val}%</span>
                      </div>
                      <div style={{ height: "3px", background: "#1a2535", borderRadius: "2px", marginBottom: "8px" }}>
                        <div style={{ height: "3px", width: `${Math.min(val, 100)}%`, background: color, borderRadius: "2px", transition: "width 0.4s ease" }} />
                      </div>
                    </div>
                  ))}
                </div>
                <div style={{ marginTop: "4px", fontSize: "11px", color: "#475569" }}>
                  {selectedMetrics.connections} connections
                </div>
                <div style={{ marginTop: "8px" }}>
                  <div style={{ fontSize: "10px", color: "#334155", marginBottom: "5px" }}>NEIGHBORS</div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "4px" }}>
                    {selectedMetrics.neighbors.map(nb => (
                      <span key={nb} onClick={() => setSelectedNode(nb)} style={{ fontSize: "10px", padding: "2px 6px", background: "#1a2535", borderRadius: "3px", color: "#64748b", cursor: "pointer", border: "1px solid #1a2535" }}>{nb}</span>
                    ))}
                  </div>
                </div>
              </div>
            </>
          ) : (
            <>
              <div style={s.sectionHead}>Graph Overview</div>
              <div style={{ marginBottom: "14px" }}>
                {[
                  ["Nodes", nodes.length],
                  ["Edges", edges.length],
                  ["Communities", communityList.length],
                  ["Avg Degree", (edges.length * 2 / nodes.length).toFixed(1)],
                ].map(([label, val]) => (
                  <div key={label} style={s.metricRow}>
                    <span style={s.metricLabel}>{label}</span>
                    <span style={s.metricVal}>{val}</span>
                  </div>
                ))}
              </div>
            </>
          )}

          {/* Communities */}
          <div style={s.sectionHead}>Communities</div>
          <div style={{ marginBottom: "14px" }}>
            {communityList.map(c => (
              <div key={c} onClick={() => setFilterCommunity(filterCommunity === c ? null : c)}
                style={{ display: "flex", alignItems: "center", gap: "8px", padding: "6px 8px", borderRadius: "4px", cursor: "pointer", background: filterCommunity === c ? "#0f1c2e" : "transparent", border: `1px solid ${filterCommunity === c ? COMMUNITY_COLORS[c % COMMUNITY_COLORS.length] + "44" : "transparent"}`, marginBottom: "3px" }}>
                <div style={{ width: 8, height: 8, borderRadius: "50%", background: COMMUNITY_COLORS[c % COMMUNITY_COLORS.length] }} />
                <span style={{ fontSize: "11px", color: "#64748b", flex: 1 }}>C{c + 1}</span>
                <span style={{ fontSize: "10px", color: "#334155" }}>{(communityNames[c] || []).length} nodes</span>
              </div>
            ))}
          </div>

          {/* Top nodes by PageRank */}
          <div style={s.sectionHead}>Top by PageRank</div>
          {topNodes.map((node, i) => (
            <div key={node.id} onClick={() => setSelectedNode(node.id)}
              style={{ ...s.statCard, cursor: "pointer", border: `1px solid ${selectedNode === node.id ? getNodeColor(node.id) + "66" : "#1a2535"}` }}>
              <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                <span style={{ fontSize: "10px", color: "#334155", minWidth: "14px" }}>#{i + 1}</span>
                <div style={{ width: 6, height: 6, borderRadius: "50%", background: getNodeColor(node.id) }} />
                <span style={{ fontSize: "12px", color: "#94a3b8", flex: 1 }}>{node.id}</span>
                <span style={{ fontSize: "10px", color: "#3b82f6" }}>{((metrics.pagerank[node.id] || 0) * 100).toFixed(1)}%</span>
              </div>
            </div>
          ))}

          <div style={{ marginTop: "14px", fontSize: "9px", color: "#1e3a5f", lineHeight: 1.6 }}>
            Click a node to inspect · Click community to filter · Color by metric above
          </div>
        </div>
      </div>
    </div>
  );
}
