"""PDG registration loop (plug-in: the upstream repository is not modified).

Multi-hypothesis optimizer of Wu et al. (2026a) reading distances from a precomputed lattice (Eq. 1),
with optional plateau-based early stopping (Sec. 2.3 / Appendix B).

VARIANTS: "grid_early" = plateau early stop, "grid_only" = full T iterations.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F

import registration_core as core
from models.NeuralReg.network import NeuralReg
from utilities.OwnPytorch3d import quaternion_multiply, quaternion_to_matrix
from utilities.converter import vectorToMatrix

# rank_pts: size of the fixed point subset on which the plateau signal is evaluated (P = 4000)
# plateau : (window w, relative tolerance eps, patience kappa, earliest stop iteration).
#           Checkpoints every w iterations from iteration (earliest - w) = 250; the one at 250 only initializes the
#           reference score, so the earliest possible stop is iteration 350.
# steps   : None -> core.NUM_OPTIMIZATION_STEPS (same budget T as the baseline)
DEFAULT_CFG = dict(rank_pts=4000, plateau=(50, 0.01, 2, 300), steps=None)
STATE = dict(cfg=DEFAULT_CFG, grid=None, case_id=0, run=0,
             seed_base=12345, info=None, est_s=0.0)
_ORIG = None


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ------------------------------------------------------------------ distance lattice
class DistanceGrid:
    """Trilinear lookup of a distance lattice on [-half, half]^3.
    Outside the cube: border value + Euclidean distance to the cube (restoring gradient, Eq. 1)."""

    def __init__(self, grid, half):
        self.grid, self.half = grid, half            # grid: [1,1,D,H,W], dims (z,y,x)

    def __call__(self, pts):                         # pts [A,N,3] float32
        pc = pts.clamp(-self.half, self.half)
        out = pts - pc
        p = (pc / self.half).reshape(1, 1, 1, -1, 3)
        v = F.grid_sample(self.grid, p, mode="bilinear", padding_mode="border", align_corners=True)
        v = v.view(pts.shape[:-1])
        return v + torch.sqrt((out * out).sum(-1) + 1e-12) - 1e-6


# ------------------------------------------------------------------ forward (all heads)
def _forward(model, x, x_down, k, grid):
    """Coarse score of all heads on x_down, fine score of the top-k heads on x; both read from the lattice."""
    H = model.num_heads
    with torch.autocast(device_type="cuda", dtype=model.amp_dtype, enabled=model.use_amp and x.is_cuda):
        f = model.encoder(model.feature_initialization)
        t = torch.tanh(model.t_head(f).view(H, 3))
        q_pred = F.normalize(torch.tanh(model.q_head(f).view(H, 4)), dim=-1)
        q = quaternion_multiply(q_pred, model.init_quaternions)
        rot = quaternion_to_matrix(q)
        cpts = (torch.matmul(rot, x_down) + t.unsqueeze(-1)).transpose(1, 2)
        with torch.autocast(device_type="cuda", enabled=False):
            d = grid(cpts.float())
        coarse = model._aggregate(d).float()
        scores = coarse
        kk = min(k, coarse.numel())
        if kk > 0:
            idx = coarse.topk(k=kk, largest=False).indices
            rpts = (torch.matmul(rot[idx], x) + t[idx].unsqueeze(-1)).transpose(1, 2)
            with torch.autocast(device_type="cuda", enabled=False):
                dr = grid(rpts.float())
            scores = coarse.clone()
            scores[idx] = model._aggregate(dr).float()
    b = scores.argmin()
    return scores, t[b], q[b]


@torch.no_grad()
def _rank_scores(model, x, grid):
    """Fresh coarse score of all heads on a FIXED point subset x [1,3,P] (plateau signal)."""
    H = model.num_heads
    with torch.autocast(device_type="cuda", dtype=model.amp_dtype, enabled=model.use_amp and x.is_cuda):
        f = model.encoder(model.feature_initialization)
        t = torch.tanh(model.t_head(f).view(H, 3))
        q_pred = F.normalize(torch.tanh(model.q_head(f).view(H, 4)), dim=-1)
        q = quaternion_multiply(q_pred, model.init_quaternions)
        pts = (torch.matmul(quaternion_to_matrix(q), x) + t.unsqueeze(-1)).transpose(1, 2)
        with torch.autocast(device_type="cuda", enabled=False):
            d = grid(pts.float())
        return model._aggregate(d).float()


# ------------------------------------------------------------------ plateau detector
class Plateau:
    """Plateau detector on checkpoint values v (lower = better), one checkpoint every `win` iterations."""

    def __init__(self, win, tol, pat, pmin):
        self.win, self.tol, self.pat, self.pmin = int(win), float(tol), int(pat), int(pmin)
        self.reset()

    def reset(self):
        self.best, self.bad = float("inf"), 0

    def due(self, n):
        return n % self.win == 0 and n >= self.pmin - self.win

    def update(self, n, v):
        if not np.isfinite(v):
            return False
        if np.isfinite(self.best):
            gain = (self.best - v) / max(self.best, 1e-12)
            self.bad = 0 if gain >= self.tol else self.bad + 1
        self.best = min(self.best, v)
        return n >= self.pmin and self.bad >= self.pat


# ------------------------------------------------------------------ optimisation
def _attempt(x_all, udf, ds, H, n_coarse, K, cfg, grid, seed):
    dev = core.DEVICE
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = NeuralReg(udf_network=udf.float(), num_heads=H, refine_topk_heads=K,
                      score_mode=core.SCORE_MODE, trim_keep=core.TRIM_KEEP).float().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    scale, n_pts, n_samp = ds.shape_scale, x_all.shape[2], core.NUM_SAMPLED_POINTS
    steps = cfg.get("steps") or core.NUM_OPTIMIZATION_STEPS
    # dedicated generator: the fixed subset must not consume the global RNG
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed) + 1)
    x_fix = x_all[:, :, torch.randperm(n_pts, device=dev, generator=g)[: min(n_pts, int(cfg["rank_pts"]))]]
    plat = Plateau(*cfg["plateau"])

    best_val = torch.full((), float("inf"), device=dev)
    best_t, best_q = torch.zeros(3, device=dev), torch.tensor([1.0, 0, 0, 0], device=dev)
    steps_run = steps

    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(n_pts, device=dev)[:n_samp]
        scores, t_b, q_b = _forward(model, x_all[:, :, idx], x_all[:, :, idx[:n_coarse]], K, grid)
        s_mm = scores * scale
        (s_mm.sum() / H).backward()
        opt.step()
        with torch.no_grad():                      # final pose = lowest-scoring hypothesis over all iterations
            cur = s_mm.min()
            better = cur < best_val
            best_val = torch.where(better, cur, best_val)
            best_t = torch.where(better, t_b.detach().float(), best_t)
            best_q = torch.where(better, q_b.detach().float(), best_q)

        if plat.due(it + 1):
            v = float(_rank_scores(model, x_fix, grid).min()) * scale
            if plat.update(it + 1, v):
                steps_run = it + 1
                break
    return best_t, best_q, steps_run


def _estimate_fast(pcd, udf, ds, H, n_coarse, K):
    st = STATE
    x_all = torch.tensor(np.asarray(pcd.points).T.reshape(1, 3, -1)).float().to(core.DEVICE)
    seed = (st["seed_base"] + 1_000_003 * st["case_id"] + 7919 * (st["run"] + 1)) % (2 ** 31 - 1)
    t, q, steps = _attempt(x_all, udf, ds, H, n_coarse, K, st["cfg"], st["grid"], seed)
    st["info"] = dict(steps_run=steps)
    return vectorToMatrix(t.cpu().numpy(), q.cpu().numpy(), quat=True)


# ------------------------------------------------------------------ patching (times every call)
def install():
    global _ORIG
    if _ORIG is None:
        _ORIG = core.estimate_transformation

    def patched(pcd_intraoperative_moved, udf_network, dataset_preoperative, num_heads, size_coarse_pcd,
                refine_heads):
        STATE["info"] = None
        _sync()
        t0 = time.perf_counter()
        T = _estimate_fast(pcd_intraoperative_moved, udf_network, dataset_preoperative, num_heads, size_coarse_pcd,
               refine_heads)
        _sync()
        STATE["est_s"] = time.perf_counter() - t0
        return T

    core.estimate_transformation = patched


def uninstall():
    global _ORIG
    if _ORIG is not None:
        core.estimate_transformation = _ORIG
        _ORIG = None


VARIANTS = {
    "grid_early": DEFAULT_CFG,
    "grid_only": dict(DEFAULT_CFG, plateau=(50, 0.01, 2, 10 ** 9)),     # never stops early -> full T iterations
}
