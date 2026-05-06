"""Dual-view dataset.

Each cell is represented by two parallel views:

    view A (Xa)  — high-variance genes (HVG)
    view B (Xb)  — curated marker genes (with cell-type membership)

For each batch we:
  1) optionally apply gene-dropout for self-supervised augmentation,
  2) take the top-k expressed genes from each view as the transformer input,
  3) attach the marker-membership row for each picked marker gene.
"""
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class DualViewDataset(Dataset):
    """Yield ``(idx, xa, xb, xa_aug, xb_aug, ids_a, vals_a, ids_b, vals_b, memb_b, batch_label)``.

    Parameters
    ----------
    Xa, Xb : (n_cells, x_dim_a/b) ndarray
        Log-normalised expression for the two views.
    gene_ids_a, gene_ids_b : (x_dim_*,) int ndarray
        Vocab indices of the genes in each view (column order of Xa/Xb).
    marker_membership : (x_dim_b, n_celltypes) ndarray
        Row-normalised membership matrix for marker genes.
    batch_labels : (n_cells,) int ndarray
        Integer batch IDs (donor / patient / sample).
    n_tokens : int
        Top-k expressed genes kept per cell per view (transformer seq len).
    gene_dropout : float
        Bernoulli dropout rate on raw expression — only applied when ``training``.
    training : bool
        If False, gene_dropout is forced to 0 (clean encoding for inference).
    """

    def __init__(
        self,
        Xa: np.ndarray,
        Xb: np.ndarray,
        gene_ids_a: np.ndarray,
        gene_ids_b: np.ndarray,
        marker_membership: np.ndarray,
        batch_labels: np.ndarray,
        n_tokens: int = 32,
        gene_dropout: float = 0.0,
        training: bool = True,
    ):
        self.Xa = torch.from_numpy(Xa).float()
        self.Xb = torch.from_numpy(Xb).float()
        self.gene_ids_a = torch.from_numpy(gene_ids_a).long()
        self.gene_ids_b = torch.from_numpy(gene_ids_b).long()
        self.marker_membership = torch.from_numpy(marker_membership).float()
        self.batch_labels = torch.from_numpy(batch_labels).long()
        self.n_tokens = n_tokens
        self.gene_dropout = gene_dropout
        self.training = training

    def __len__(self) -> int:
        return len(self.Xa)

    def _get_top_k(self, x: torch.Tensor, vocab_ids: torch.Tensor):
        k = min(self.n_tokens, len(vocab_ids))
        vals, idxs = torch.topk(x, k)
        return vocab_ids[idxs], vals, idxs

    def __getitem__(self, idx: int) -> Tuple:
        xa, xb, bl = self.Xa[idx], self.Xb[idx], self.batch_labels[idx]
        if self.training and self.gene_dropout > 0:
            xa_aug = xa * torch.bernoulli(torch.full_like(xa, 1.0 - self.gene_dropout))
            xb_aug = xb * torch.bernoulli(torch.full_like(xb, 1.0 - self.gene_dropout))
        else:
            xa_aug, xb_aug = xa, xb
        ids_a, vals_a, _ = self._get_top_k(xa_aug, self.gene_ids_a)
        ids_b, vals_b, idxs_b = self._get_top_k(xb_aug, self.gene_ids_b)
        memb_b = self.marker_membership[idxs_b]
        return (idx, xa, xb, xa_aug, xb_aug, ids_a, vals_a, ids_b, vals_b, memb_b, bl)
