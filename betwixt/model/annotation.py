"""Annotation variant: HybridDualViewBiXT + classification head.

Two head variants:

  ClassificationHead              — plain MLP on top of fused z (no marker prior)
  MarkerAwareClassificationHead   — MLP logits + a marker-prior bias term computed
                                    directly from the input expression of marker
                                    genes weighted by the (gene × celltype)
                                    membership matrix.

The marker prior is a fully-interpretable additive bias on the class logits:

    marker_logit[i, c]  =  sum_g  X_marker[i, g]  *  membership[g, c]

i.e. for each cell, sum the (log-normalised) expression of every marker gene,
weighted by how strongly that gene marks each celltype. The bias is added to
the MLP head logits with a learned non-negative scalar α (so the network can
choose how much to trust the prior).
"""
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import HybridDualViewBiXT


class ClassificationHead(nn.Module):
    """Plain 3-layer MLP classifier on top of cell embedding."""

    def __init__(self, d_model: int, n_celltypes: int,
                 hidden: Optional[int] = None, dropout: float = 0.1, nlayers: int = 3):
        super().__init__()
        hidden = hidden or d_model
        layers = []
        in_d = d_model
        for _ in range(nlayers - 1):
            layers += [nn.Linear(in_d, hidden), nn.LayerNorm(hidden),
                       nn.ReLU(), nn.Dropout(dropout)]
            in_d = hidden
        layers.append(nn.Linear(in_d, n_celltypes))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, marker_expr: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.net(z)


class MarkerAwareClassificationHead(nn.Module):
    """MLP head + additive marker-prior bias on the logits.

    Parameters
    ----------
    d_model : int
        Cell embedding dimension.
    n_celltypes : int
        Number of cell types to predict.
    membership : (n_marker_genes, n_celltypes) tensor
        Row-normalised marker membership matrix (registered as buffer).
    init_alpha : float
        Initial value of the learnable scalar that mixes marker prior into logits.
    """

    def __init__(self, d_model: int, n_celltypes: int,
                 membership: torch.Tensor,
                 hidden: Optional[int] = None, dropout: float = 0.1, nlayers: int = 3,
                 init_alpha: float = 1.0):
        super().__init__()
        hidden = hidden or d_model
        layers = []
        in_d = d_model
        for _ in range(nlayers - 1):
            layers += [nn.Linear(in_d, hidden), nn.LayerNorm(hidden),
                       nn.ReLU(), nn.Dropout(dropout)]
            in_d = hidden
        layers.append(nn.Linear(in_d, n_celltypes))
        self.net = nn.Sequential(*layers)

        self.register_buffer("membership", membership.float())
        self.alpha_raw = nn.Parameter(torch.tensor(float(init_alpha)).log())
        self.bn_marker = nn.BatchNorm1d(n_celltypes, affine=False)

    @property
    def alpha(self) -> torch.Tensor:
        return self.alpha_raw.exp()

    def forward(self, z: torch.Tensor, marker_expr: torch.Tensor) -> torch.Tensor:
        if marker_expr is None:
            raise ValueError("MarkerAwareClassificationHead requires `marker_expr` input.")
        emb_logits = self.net(z)
        marker_logits = marker_expr @ self.membership
        marker_logits = self.bn_marker(marker_logits)
        return emb_logits + self.alpha * marker_logits


class HybridDualViewBiXTAnnot(nn.Module):
    """Trained backbone (frozen or jointly trained) + classification head.

    The backbone is exactly :class:`HybridDualViewBiXT`. The head is either
    :class:`ClassificationHead` (no marker info) or
    :class:`MarkerAwareClassificationHead` (marker prior added to logits).
    """

    def __init__(self, backbone: HybridDualViewBiXT,
                 head: nn.Module,
                 freeze_backbone: bool = False):
        super().__init__()
        self.backbone = backbone
        self.head = head
        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True
        self.backbone.train()

    def forward(
        self,
        xa: torch.Tensor,
        xb: torch.Tensor,
        ids_a: torch.Tensor,
        vals_a: torch.Tensor,
        ids_b: torch.Tensor,
        vals_b: torch.Tensor,
        memb_b: torch.Tensor,
        batch_labels: torch.Tensor,
        marker_expr: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        out = self.backbone.encode(xa, xb, ids_a, vals_a, ids_b, vals_b, memb_b)
        out["cls_logits"] = self.head(out["z"], marker_expr=marker_expr)
        return out
