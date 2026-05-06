"""Gene / cell-type tokenization helpers.

The model uses a local vocabulary (one ID per gene in the current AnnData).
For the marker view we additionally build a (gene x celltype) membership matrix
that lets each marker token carry its prior cell-type identity into the model.
"""
from typing import Dict, List, Mapping

import numpy as np


def build_local_vocab(gene_list: List[str]) -> Dict[str, int]:
    """Map each gene symbol to a unique integer index."""
    return {gene: i for i, gene in enumerate(gene_list)}


def build_celltype_vocab(marker_map: Mapping[str, List[str]]) -> Dict[str, int]:
    """Sort cell types alphabetically and assign integer IDs (deterministic)."""
    return {ct: i for i, ct in enumerate(sorted(marker_map.keys()))}


def build_marker_membership_matrix(
    marker_gene_names: List[str],
    marker_map: Mapping[str, List[str]],
    celltype_vocab: Mapping[str, int],
) -> np.ndarray:
    """Membership matrix M of shape (n_marker_genes, n_celltypes).

    M[g, c] = 1 / (number of cell types gene g marks)  if gene g marks cell type c
              0                                        otherwise

    Row-wise normalisation downweights promiscuous markers so that a gene
    marking many cell types contributes equally split signal.
    """
    n_celltypes = len(celltype_vocab)
    name_to_idx = {name: i for i, name in enumerate(marker_gene_names)}
    gene2celltypes: Dict[int, List[int]] = {}
    for ct, genes in marker_map.items():
        ct_id = celltype_vocab[ct]
        for g in genes:
            if g in name_to_idx:
                gene2celltypes.setdefault(name_to_idx[g], []).append(ct_id)
    mat = np.zeros((len(marker_gene_names), n_celltypes), dtype=np.float32)
    for gene_idx, ct_ids in gene2celltypes.items():
        for ct_id in ct_ids:
            mat[gene_idx, ct_id] = 1.0
    gene_freq = mat.sum(axis=1, keepdims=True).clip(1)
    return mat / gene_freq
