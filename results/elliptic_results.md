# Elliptic benchmark (all features)

Split: temporal: train t<=29, val t30-34, test t>34. Threshold: chosen on validation to maximise illicit F1. Mean ± std over 3 seeds. Test set: 16,670 labelled transactions, 1,083 illicit.

| Model | AUC-PR | AUC-ROC | Illicit F1 | Precision | Recall |
|---|---|---|---|---|---|
| LogReg (no graph) | 0.202 ± 0.000 | 0.848 ± 0.000 | 0.304 ± 0.000 | 0.188 ± 0.000 | 0.801 ± 0.000 |
| RandomForest (no graph) | 0.767 ± 0.002 | 0.890 ± 0.003 | 0.572 ± 0.162 | 0.524 ± 0.274 | 0.740 ± 0.023 |
| MLP (no graph) | 0.312 ± 0.018 | 0.858 ± 0.004 | 0.459 ± 0.022 | 0.351 ± 0.027 | 0.665 ± 0.017 |
| GCN | 0.452 ± 0.031 | 0.855 ± 0.010 | 0.497 ± 0.010 | 0.462 ± 0.048 | 0.549 ± 0.050 |
| GraphSAGE | 0.395 ± 0.045 | 0.853 ± 0.007 | 0.410 ± 0.028 | 0.294 ± 0.031 | 0.685 ± 0.017 |
| GAT | 0.541 ± 0.022 | 0.879 ± 0.011 | 0.455 ± 0.022 | 0.354 ± 0.036 | 0.647 ± 0.039 |
