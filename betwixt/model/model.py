"""HybridDualViewBiXT — the core self-supervised dual-view model.

Two parallel paths process the same cell:

  Path 1 (dense MLP-VAE):     Xa, Xb → ScaleXEncoder → z_a_enc / z_b_enc
  Path 2 (token transformer): top-k genes + values + (optional marker membership)
                              → BiXT cross-attention blocks → CLS token state

The two paths are then mixed via a learned per-sample gate (z_a, z_b), and
the two views are fused into a single z (used downstream for clustering /
annotation). Decoders are batch-conditioned: ``[z, batch_emb]`` → recon. The
encoder never sees the batch label, so it must learn batch-invariant features
to enable accurate reconstruction.
"""
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer

from .attention import BiXTBlock
from .components import (
    BatchLabelEncoder,
    CellTypeMembershipEncoder,
    ContinuousValueEncoder,
    GeneEncoder,
    ScaleXDecoder,
    ScaleXEncoder,
)


class HybridDualViewBiXT(nn.Module):
    """Self-supervised dual-view BiXT model.

    Parameters
    ----------
    vocab_size : int
        Number of unique gene tokens (size of local vocab).
    x_dim_a, x_dim_b : int
        Number of features in dense view A (HVG) and view B (markers).
    n_celltypes : int
        Number of cell types in the marker prior (used by view-B membership encoder).
    num_batches : int
        Number of batches (donors / patients / SRX). Used for decoder conditioning.
    d_model : int
        Common token dimension and latent dimension.
    fuse_mode : {"gated", "mean"}
        How to combine z_a and z_b into the fused embedding z.
    """

    def __init__(
        self,
        vocab_size: int,
        x_dim_a: int,
        x_dim_b: int,
        n_celltypes: int,
        num_batches: int,
        d_model: int = 64,
        dim_attn: Optional[int] = None,
        nhead: int = 8,
        n_intra_layers: int = 1,
        n_cross_layers: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        drop_path_rate: float = 0.1,
        enc_hid: int = 512,
        enc_layers: int = 2,
        dec_hid: int = 512,
        dec_layers: int = 2,
        fuse_mode: str = "gated",
    ):
        super().__init__()
        self.d_model = d_model
        self.fuse_mode = fuse_mode
        dim_attn = dim_attn or d_model
        intra_d_hid = d_model * int(mlp_ratio)

        self.mlp_enc_a = ScaleXEncoder(x_dim_a, enc_hid, d_model, enc_layers, "layernorm")
        self.mlp_enc_b = ScaleXEncoder(x_dim_b, enc_hid, d_model, enc_layers, "layernorm")

        self.gene_encoder = GeneEncoder(vocab_size, d_model)
        self.value_encoder = ContinuousValueEncoder(d_model, dropout)
        self.celltype_encoder = CellTypeMembershipEncoder(n_celltypes, d_model)
        self.batch_encoder = BatchLabelEncoder(num_batches, d_model)

        self.cls_norm_a = nn.LayerNorm(d_model)
        self.cls_norm_b = nn.LayerNorm(d_model)

        self.intra_attn_a = TransformerEncoder(
            TransformerEncoderLayer(d_model, nhead, intra_d_hid, dropout, batch_first=True),
            n_intra_layers)
        self.intra_attn_b = TransformerEncoder(
            TransformerEncoderLayer(d_model, nhead, intra_d_hid, dropout, batch_first=True),
            n_intra_layers)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, n_cross_layers)]
        self.bixt_blocks = nn.ModuleList([
            BiXTBlock(d_model, d_model, dim_attn, nhead, nhead,
                      mlp_ratio, True, True, dropout, 0.0, dpr[i])
            for i in range(n_cross_layers)])

        self.final_norm_a = nn.LayerNorm(d_model)
        self.final_norm_b = nn.LayerNorm(d_model)

        self.path_gate_a = nn.Linear(d_model * 2, d_model)
        self.path_gate_b = nn.Linear(d_model * 2, d_model)

        if fuse_mode == "gated":
            self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())

        dec_in = d_model * 2  # [z, batch_emb]
        self.dec_a = ScaleXDecoder(dec_in, dec_hid, x_dim_a, dec_layers, "layernorm")
        self.dec_b = ScaleXDecoder(dec_in, dec_hid, x_dim_b, dec_layers, "layernorm")
        self.cross_dec_a = ScaleXDecoder(dec_in, dec_hid, x_dim_a, dec_layers, "layernorm")
        self.cross_dec_b = ScaleXDecoder(dec_in, dec_hid, x_dim_b, dec_layers, "layernorm")

        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    if "mlp" in name or "ffn" in name:
                        nn.init.normal_(module.bias, std=1e-6)
                    else:
                        nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.trunc_normal_(module.weight, std=0.02)

    def encode(
        self,
        xa: torch.Tensor,
        xb: torch.Tensor,
        ids_a: torch.Tensor,
        vals_a: torch.Tensor,
        ids_b: torch.Tensor,
        vals_b: torch.Tensor,
        memb_b: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run both paths and produce z_a / z_b / fused z (no decoder)."""
        enc_a = self.mlp_enc_a(xa)
        enc_b = self.mlp_enc_b(xb)
        z_a_enc, z_b_enc = enc_a["z"], enc_b["z"]

        tokens_a = self.gene_encoder(ids_a) + self.value_encoder(vals_a)
        tokens_b = (self.gene_encoder(ids_b) + self.value_encoder(vals_b)
                    + self.celltype_encoder(memb_b))

        cls_a = self.cls_norm_a(z_a_enc).unsqueeze(1)
        cls_b = self.cls_norm_b(z_b_enc).unsqueeze(1)
        tokens_a = torch.cat([cls_a, tokens_a], dim=1)
        tokens_b = torch.cat([cls_b, tokens_b], dim=1)

        tokens_a = self.intra_attn_a(tokens_a)
        tokens_b = self.intra_attn_b(tokens_b)
        for block in self.bixt_blocks:
            tokens_a, tokens_b = block(tokens_a, tokens_b)

        z_a_bixt = self.final_norm_a(tokens_a[:, 0, :])
        z_b_bixt = self.final_norm_b(tokens_b[:, 0, :])

        alpha_a = torch.sigmoid(self.path_gate_a(torch.cat([z_a_enc, z_a_bixt], dim=-1)))
        alpha_b = torch.sigmoid(self.path_gate_b(torch.cat([z_b_enc, z_b_bixt], dim=-1)))
        z_a = alpha_a * z_a_enc + (1 - alpha_a) * z_a_bixt
        z_b = alpha_b * z_b_enc + (1 - alpha_b) * z_b_bixt

        if self.fuse_mode == "gated":
            g = self.gate(torch.cat([z_a, z_b], dim=-1))
            z = g * z_a + (1 - g) * z_b
        else:
            z = (z_a + z_b) / 2

        return {
            "z": z, "z_a": z_a, "z_b": z_b,
            "z_a_pre": z_a_enc, "z_b_pre": z_b_enc,
            "mu_a": enc_a["mu"], "var_a": enc_a["var"],
            "mu_b": enc_b["mu"], "var_b": enc_b["var"],
        }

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
    ) -> Dict[str, torch.Tensor]:
        out = self.encode(xa, xb, ids_a, vals_a, ids_b, vals_b, memb_b)

        batch_emb = self.batch_encoder(batch_labels)
        z_decode = torch.cat([out["z"], batch_emb], dim=-1)
        z_a_decode = torch.cat([out["z_a"], batch_emb], dim=-1)
        z_b_decode = torch.cat([out["z_b"], batch_emb], dim=-1)

        out["recon_a"] = self.dec_a(z_decode)["recon"]
        out["recon_b"] = self.dec_b(z_decode)["recon"]
        out["z_a_decode"] = z_a_decode
        out["z_b_decode"] = z_b_decode
        return out
