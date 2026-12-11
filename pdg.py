"""Precomputed point-cloud Distance Grid (PDG), Sec. 2.2 of the paper.

Euclidean distance from every lattice vertex to the nearest point of the sampled preoperative surface (KD-tree, CPU),
queried by trilinear interpolation with the Eq. (1) penalty outside the lattice (see fastreg.DistanceGrid).
Training-free and deterministic given the preoperative point cloud.

Also contains an optional diagnostic: logging the score of the returned pose and of the ground-truth pose under
the same field (used for the objective analysis of Sec. 3.2: the returned pose scored lower than the GT pose).
"""
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

import fastreg as fr
import registration_core as core


@torch.no_grad()
def build_pdg(ds, voxel_mm=2.0, half=0.6):
    """Lattice on [-half, half]^3 with N = ceil(2*half*l/voxel) + 1 samples per axis."""
    C = ds.pcd_gt.float().cpu().numpy()
    dev = ds.pcd_gt.device
    res = int(np.ceil(2 * half * float(ds.shape_scale) / voxel_mm)) + 1
    ax = torch.linspace(-half, half, res).numpy()
    gz, gy, gx = np.meshgrid(ax, ax, ax, indexing="ij")
    xyz = np.stack([gx, gy, gz], -1).reshape(-1, 3)
    tree, out = cKDTree(C), np.empty(xyz.shape[0], np.float32)
    for i in range(0, xyz.shape[0], 4_000_000):
        out[i:i + 4_000_000] = tree.query(xyz[i:i + 4_000_000], workers=-1)[0]
    vals = torch.from_numpy(out).to(dev).reshape(1, 1, res, res, res)
    return fr.DistanceGrid(vals, half), res


class NoUDF(nn.Module):
    """Placeholder for the network argument required by the upstream API; never queried."""

    def udf(self, x):
        raise RuntimeError("PDG registration does not use a UDF network")


# ------------------------------------------------------------------ optional score logging
def agg(d, mode):
    """d: [1, N] field values -> [1] score (mirrors NeuralReg._aggregate for the modes used here)."""
    if mode == "meanmax":
        return 0.5 * d.mean(1) + 0.5 * d.max(1).values
    if mode == "mean":
        return d.mean(1)
    if mode == "max":
        return d.max(1).values
    if mode == "trimmed":
        k = max(1, int(round(float(core.TRIM_KEEP) * d.shape[1])))
        return d.topk(k, dim=1, largest=False).values.mean(1)
    if mode == "median":
        return d.median(1).values
    raise ValueError(f"score_mode {mode!r} not supported")


_INNER = None


def _score_wrapper(*args, **kw):
    res = _INNER(*args, **kw)
    info, grid = fr.STATE.get("info"), fr.STATE.get("grid")
    if info is None or grid is None:
        return res
    try:
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(kw["src_pcd_moved"].points), dtype=torch.float32, device=core.DEVICE)
            for name, T in (("est", args[0]), ("gt", args[1])):
                T = torch.as_tensor(np.asarray(T), dtype=torch.float32, device=x.device)
                p = (x @ T[:3, :3].T + T[:3, 3]).unsqueeze(0)
                info[f"{name}_score"] = float(agg(grid(p), core.SCORE_MODE)) * float(kw["translation_scale"])
    except Exception as e:                                   # noqa: BLE001  diagnostics never kill a run
        info["score_err"] = repr(e)[:200]
    return res


def install_score_logging():
    """Adds columns est_score / gt_score (mm) to the per-run results. Evaluation only, not part of the timed loop."""
    global _INNER
    if _INNER is None:
        _INNER = core.compute_RTE_RRE_pcds
        core.compute_RTE_RRE_pcds = _score_wrapper
