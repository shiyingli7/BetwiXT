"""Training loops (self-supervised + supervised classifier) and inference helper."""
import copy
import math
from typing import Callable, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import logger
from .loss import cosine_alignment, kl_div
from .model.annotation import HybridDualViewBiXTAnnot
from .model.model import HybridDualViewBiXT


def _cosine_warmup_lambda(warmup_epochs: int, n_epoch: int) -> Callable[[int], float]:
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return epoch / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, n_epoch - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_lambda


def train_model(
    model: HybridDualViewBiXT,
    trainloader: DataLoader,
    testloader: DataLoader,
    *,
    device: str = "cuda",
    n_epoch: int = 150,
    lr: float = 5e-4,
    weight_decay: float = 5e-4,
    beta: float = 0.01,
    lambda_align: float = 1.0,
    patience: int = 20,
    warmup_epochs: int = 5,
    min_epochs: int = 40,
    log_every: int = 10,
) -> HybridDualViewBiXT:
    """Self-supervised pretraining loop.

    Loss = MSE(recon_a) + MSE(recon_b) + MSE(cross_a) + MSE(cross_b)
           + KL(mu_a, var_a) + KL(mu_b, var_b)  (KL warmed in)
           + lambda_align * cosine_alignment(z_a, z_b)
    """
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _cosine_warmup_lambda(warmup_epochs, n_epoch))
    best_vloss = float("inf")
    best_state = None
    wait = 0

    for epoch in range(n_epoch):
        kl_weight = min(beta, beta * (epoch / (n_epoch * 0.6)))
        model.train()
        tloss = 0.0
        for batch in trainloader:
            (idx, xa_clean, xb_clean, xa_aug, xb_aug,
             ids_a, vals_a, ids_b, vals_b, memb_b, bl) = batch
            xa_clean, xb_clean = xa_clean.to(device), xb_clean.to(device)
            xa_aug, xb_aug = xa_aug.to(device), xb_aug.to(device)
            ids_a, vals_a = ids_a.to(device), vals_a.to(device)
            ids_b, vals_b = ids_b.to(device), vals_b.to(device)
            memb_b, bl = memb_b.to(device), bl.to(device)

            out = model(xa_aug, xb_aug, ids_a, vals_a, ids_b, vals_b, memb_b, bl)
            recon_a = F.mse_loss(out["recon_a"], xa_clean, reduction="sum")
            recon_b = F.mse_loss(out["recon_b"], xb_clean, reduction="sum")
            cross_a = model.cross_dec_a(out["z_b_decode"])["recon"]
            cross_b = model.cross_dec_b(out["z_a_decode"])["recon"]
            cross_a_loss = F.mse_loss(cross_a, xa_clean, reduction="sum")
            cross_b_loss = F.mse_loss(cross_b, xb_clean, reduction="sum")
            kl = (kl_div(out["mu_a"], out["var_a"]) + kl_div(out["mu_b"], out["var_b"])) * kl_weight
            align = cosine_alignment(out["z_a"], out["z_b"]) * lambda_align

            loss = recon_a + recon_b + cross_a_loss + cross_b_loss + kl + align
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tloss += loss.item()
        scheduler.step()

        model.eval()
        vloss = 0.0
        with torch.no_grad():
            for batch in testloader:
                (idx, xa_clean, xb_clean, xa_aug, xb_aug,
                 ids_a, vals_a, ids_b, vals_b, memb_b, bl) = batch
                xa_clean, xb_clean = xa_clean.to(device), xb_clean.to(device)
                ids_a, vals_a = ids_a.to(device), vals_a.to(device)
                ids_b, vals_b = ids_b.to(device), vals_b.to(device)
                memb_b, bl = memb_b.to(device), bl.to(device)
                out = model(xa_clean, xb_clean, ids_a, vals_a, ids_b, vals_b, memb_b, bl)
                cross_a_v = model.cross_dec_a(out["z_b_decode"])["recon"]
                cross_b_v = model.cross_dec_b(out["z_a_decode"])["recon"]
                vloss += (
                    F.mse_loss(out["recon_a"], xa_clean, reduction="sum")
                    + F.mse_loss(out["recon_b"], xb_clean, reduction="sum")
                    + F.mse_loss(cross_a_v, xa_clean, reduction="sum")
                    + F.mse_loss(cross_b_v, xb_clean, reduction="sum")
                    + (kl_div(out["mu_a"], out["var_a"]) + kl_div(out["mu_b"], out["var_b"])) * kl_weight
                ).item()

        avg_vloss = vloss / len(testloader.dataset)
        avg_tloss = tloss / len(trainloader.dataset)
        if (epoch + 1) % log_every == 0:
            logger.info(
                f"Epoch {epoch+1:3d} | Train: {avg_tloss:.4f} | Val: {avg_vloss:.4f} "
                f"| LR: {scheduler.get_last_lr()[0]:.2e} | Wait: {wait}"
            )
        if avg_vloss < best_vloss:
            best_vloss = avg_vloss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        elif epoch >= min_epochs:
            wait += 1
            if wait >= patience:
                logger.info(f"  Early stopping at epoch {epoch+1} (best val: {best_vloss:.4f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info(f"  Restored best model (val loss: {best_vloss:.4f})")
    return model


def encode(
    model: HybridDualViewBiXT,
    loader: DataLoader,
    *,
    device: str = "cuda",
) -> Dict[str, np.ndarray]:
    """Run the model in eval mode and return ``{z, z_a_pre, z_b_pre}``.

    The dataloader must yield items in the same dataset-index order as the
    underlying ``DualViewDataset`` (i.e. ``shuffle=False``); we use the per-item
    ``idx`` to scatter results back into the original cell ordering.
    """
    model.eval()
    n_cells = len(loader.dataset)
    d = model.d_model
    Z = np.zeros((n_cells, d), dtype=np.float32)
    Z_a = np.zeros((n_cells, d), dtype=np.float32)
    Z_b = np.zeros((n_cells, d), dtype=np.float32)
    with torch.no_grad():
        for batch in loader:
            (idxs, xa_c, xb_c, _, _, idsa, valsa, idsb, valsb, memb_b, bl) = batch
            out = model(
                xa_c.to(device), xb_c.to(device),
                idsa.to(device), valsa.to(device),
                idsb.to(device), valsb.to(device),
                memb_b.to(device), bl.to(device),
            )
            np_idx = idxs.numpy()
            Z[np_idx] = out["z"].cpu().numpy()
            Z_a[np_idx] = out["z_a_pre"].cpu().numpy()
            Z_b[np_idx] = out["z_b_pre"].cpu().numpy()
    return {"z": Z, "z_a_pre": Z_a, "z_b_pre": Z_b}


def train_classifier(
    model: HybridDualViewBiXTAnnot,
    trainloader: DataLoader,
    valloader: DataLoader,
    celltype_labels_train: np.ndarray,
    celltype_labels_val: np.ndarray,
    *,
    device: str = "cuda",
    n_epoch: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    warmup_epochs: int = 2,
    patience: int = 8,
    min_epochs: int = 5,
    marker_expr_train: Optional[np.ndarray] = None,
    marker_expr_val: Optional[np.ndarray] = None,
    class_weights: Optional[torch.Tensor] = None,
    log_every: int = 1,
) -> HybridDualViewBiXTAnnot:
    """Train just the classification head (or backbone+head if not frozen).

    The dataloaders must yield items in dataset-index order (use Subset with
    ``shuffle=False`` and a dedicated DataLoader, OR pass shuffle=True and
    rely on the per-item ``idx`` field). ``celltype_labels_*`` are full-length
    label arrays (n_cells,) indexed by the dataset's row index.
    ``marker_expr_*`` (if provided) is the (n_cells, n_marker_genes) array;
    its rows are indexed in the same way.
    """
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _cosine_warmup_lambda(warmup_epochs, n_epoch))

    celltype_labels_train_t = torch.from_numpy(celltype_labels_train).long()
    celltype_labels_val_t = torch.from_numpy(celltype_labels_val).long()
    me_train_t = torch.from_numpy(marker_expr_train).float() if marker_expr_train is not None else None
    me_val_t = torch.from_numpy(marker_expr_val).float() if marker_expr_val is not None else None

    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_vloss = float("inf")
    best_state = None
    wait = 0

    def _step(loader, labels_t, me_t, train: bool):
        if train:
            model.train()
            if hasattr(model, "backbone"):
                # Keep frozen backbone in eval mode (BN/dropout) if applicable
                first_param = next(model.backbone.parameters(), None)
                if first_param is not None and not first_param.requires_grad:
                    model.backbone.eval()
        else:
            model.eval()
        total_loss = 0.0
        total_correct = 0
        total_n = 0
        for batch in loader:
            (idx, xa, xb, xa_aug, xb_aug, ids_a, vals_a, ids_b, vals_b, memb_b, bl) = batch
            idx_np = idx.numpy()
            y = labels_t[idx].to(device)
            me = me_t[idx].to(device) if me_t is not None else None
            xa, xb = xa.to(device), xb.to(device)
            xa_aug, xb_aug = xa_aug.to(device), xb_aug.to(device)
            ids_a, vals_a = ids_a.to(device), vals_a.to(device)
            ids_b, vals_b = ids_b.to(device), vals_b.to(device)
            memb_b, bl = memb_b.to(device), bl.to(device)

            with torch.set_grad_enabled(train):
                out = model(
                    xa_aug if train else xa,
                    xb_aug if train else xb,
                    ids_a, vals_a, ids_b, vals_b, memb_b, bl,
                    marker_expr=me,
                )
                logits = out["cls_logits"]
                loss = criterion(logits, y)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
            total_loss += loss.item() * y.size(0)
            total_correct += (logits.argmax(-1) == y).sum().item()
            total_n += y.size(0)
        return total_loss / total_n, total_correct / total_n

    for epoch in range(n_epoch):
        train_loss, train_acc = _step(trainloader, celltype_labels_train_t, me_train_t, train=True)
        val_loss, val_acc = _step(valloader, celltype_labels_val_t, me_val_t, train=False)
        scheduler.step()
        if (epoch + 1) % log_every == 0:
            logger.info(
                f"Epoch {epoch+1:3d} | TrLoss {train_loss:.4f} TrAcc {train_acc:.4f} "
                f"| VaLoss {val_loss:.4f} VaAcc {val_acc:.4f} "
                f"| LR {scheduler.get_last_lr()[0]:.2e} Wait {wait}"
            )
        if val_loss < best_vloss:
            best_vloss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        elif epoch >= min_epochs:
            wait += 1
            if wait >= patience:
                logger.info(f"  Early stopping at epoch {epoch+1} (best val_loss={best_vloss:.4f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info(f"  Restored best classifier (val_loss={best_vloss:.4f})")
    return model
