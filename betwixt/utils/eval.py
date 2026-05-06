"""Embedding evaluation helpers (Leiden ARI/AMI sweep)."""
from typing import List, Tuple

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score


def get_resolutions(n: int = 10, lo: float = 0.0001, hi: float = 2.0) -> List[float]:
    """Reproduce the Leiden resolution sweep used in the original scripts."""
    lo_int = max(1, int(lo * 10))
    hi_int = max(lo_int, int(hi * 10))
    frac = n / 10
    return [frac * x / n for x in range(lo_int, hi_int + 1)]


def best_clustering(
    emb: np.ndarray,
    labels,
    n_neighbors: int = 30,
) -> Tuple[float, float, float]:
    """Build kNN graph on `emb`, sweep Leiden resolutions, return best (ARI, AMI, res)."""
    import anndata as ad
    import scanpy as sc

    tmp = ad.AnnData(np.zeros((len(emb), 1)))
    tmp.obs["Cell_type"] = labels
    tmp.obsm["X_emb"] = emb.astype(np.float32)
    sc.pp.neighbors(tmp, use_rep="X_emb", n_neighbors=n_neighbors)
    best_ari, best_ami, best_res = -np.inf, -np.inf, None
    for res in get_resolutions():
        sc.tl.leiden(tmp, resolution=res, key_added="leiden_tmp")
        ari = adjusted_rand_score(tmp.obs["Cell_type"].astype(str), tmp.obs["leiden_tmp"].astype(str))
        ami = adjusted_mutual_info_score(tmp.obs["Cell_type"].astype(str), tmp.obs["leiden_tmp"].astype(str))
        if ari > best_ari:
            best_ari, best_ami, best_res = ari, ami, res
    return best_ari, best_ami, best_res
