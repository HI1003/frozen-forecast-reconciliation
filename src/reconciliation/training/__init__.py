"""Train on training origins and select checkpoints on validation origins.

losses: original-scale prediction/coherence objectives.
head_training: coherent linear corrections for the BU and TD families.
hyb_family: training for HYB, HYBL and HYBN.
model_selection: feasible-first HYBN-epsilon ordering.
mlp_search_training: prediction-only checkpoint selection for MLP candidates.

Dataset-wide search grids and selection live in scripts/reconciliation/protocol.py.
"""
