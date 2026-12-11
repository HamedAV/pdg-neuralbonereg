"""PDG benchmark runner for SpineDepth, UltraBonesHip and UltraBones100k.

* perturbations depend only on --seed and the case id
* the warm-up run of every variant is discarded
* results go to <out>/cases/<case>.csv, so the script is resumable (finished cases are skipped)

Run from the root of the upstream NeuralBoneReg-implementation repo (see README):
    python run_eval.py --dataset spinedepth
"""
import argparse
import contextlib
import io
import json
import os
import random
import time
import traceback

import numpy as np
import pandas as pd
import torch

import fastreg as fr
import pdg
import registration_core as core
from models.NeuralUDF.dataset_NormalizeSpace import Dataset
from utilities.converter import filter_src_by_tgt_distance_o3d

LEVELS = ["L1", "L2", "L3", "L4", "L5"]
CONFIGS = dict(spinedepth="configs/spinedepth.yaml", ubh="configs/UltraBonesHip.yaml",
               ub100k="configs/ultrabones100k.yaml")
SEED_BASE = 12345                      # optimizer seed base (overwritten by --seed_base)
INFO_KEYS = ("est_score", "gt_score")


def set_seed(s):
    s = int(s) % (2 ** 31 - 1)
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ------------------------------------------------------------------ one registration / one case
def run_one(case, pert, run, grid, cfg):
    st = fr.STATE
    st.update(case_id=case["cid"], run=run, grid=grid, seed_base=SEED_BASE, cfg=cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        r = core.run_one_experiment(
            pcd_preoperative=case["pre"], pcd_intraoperative=case["intra"], udf_network=pdg.NoUDF(),
            dataset_preoperative=case["ds"], transformation_matrix_disturbance=pert,
            num_heads=core.NUM_HEADS, pcd_preoperative_filtered=case["pre_f"],
            size_coarse_pcd=core.SIZE_COARSE_PCD, refine_heads=core.REFINE_HEADS, run_idx=run)
    r = dict(r)
    r["time_core"] = r.pop("time", np.nan)
    r["est_s"] = st["est_s"]
    info = st["info"] or {}
    r["steps_run"] = info.get("steps_run", core.NUM_OPTIMIZATION_STEPS)
    r.update({k: v for k, v in info.items() if k in INFO_KEYS})
    return r


def evaluate_case(case, runs, voxel, half, variants):
    fr._sync(); t0 = time.perf_counter()
    grid, res = pdg.build_pdg(case["ds"], voxel, half)
    fr._sync()
    grid_s = time.perf_counter() - t0

    for v in variants:                                        # warm-up runs (discarded)
        run_one(case, case["perts"][0], -1, grid, fr.VARIANTS[v])

    rows = []
    for run in range(runs):
        k = run % len(variants)
        for v in variants[k:] + variants[:k]:                 # rotate the order to cancel clock drift
            r = run_one(case, case["perts"][run + 1], run, grid, fr.VARIANTS[v])
            rows.append(dict(config=f"pdg:{v}", case=case["name"], spec=case["spec"], level=case["level"],
                             cam=case["cam"], run=run, grid_s=grid_s, grid_res=res, **r))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ datasets
def list_cases(a):
    """Case descriptors. Case id: SpineDepth (spec*5 + level)*2 + cam; hip/legs: index in the FULL sorted stem
    list, so perturbations are identical whatever filter or resume is used."""
    csv = lambda s: [x for x in s.split(",") if x]
    if a.dataset == "spinedepth":
        from main_SpineDepth import case_stem
        excl = {(int(x.split(":")[0]), x.split(":")[1]) for x in csv(a.exclude)}
        out = []
        for s in csv(a.specimens or "2,3,4,5,6,7,8"):
            for l in csv(a.levels):
                for c in csv(a.cams):
                    if (int(s), l) in excl:
                        continue
                    stem = case_stem(int(s), l)
                    out.append(dict(name=f"{stem}_cam{c}", stem=stem, intra=f"{stem}_camera{c}", spec=int(s),
                                    level=l, cam=int(c), cid=(int(s) * 5 + LEVELS.index(l)) * 2 + int(c)))
        return out
    import glob
    stems = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{core.PREOPERATIVE_DATA_DIR}/*.stl")
                   if not f.endswith("_outer_surface.stl"))
    stems = [s for s in stems if os.path.isfile(f"{core.INTRAOPERATIVE_DATA_DIR}/{s}.xyz")]
    anat = set(csv(a.anatomies or ("fibula,tibia" if a.dataset == "ub100k" else "")))
    spec = {int(x) for x in csv(a.specimens or "")}
    return [dict(name=s, stem=s, intra=s, spec=int(s[8:10]), level=s.split("_", 1)[1], cam=0, cid=i)
            for i, s in enumerate(stems)
            if (not anat or s.split("_", 1)[1] in anat) and (not spec or int(s[8:10]) in spec)]


def prepare_case(c, a):
    ds = Dataset(data_dir=core.PREOPERATIVE_DATA_DIR, dataname=core.preoperative_dataname(c["stem"]))
    pre = core.load_preoperative_point_cloud(c["stem"], ds)
    intra = core.load_intraoperative_point_cloud(c["intra"], ds.shape_center, ds.shape_scale)
    pre_f = filter_src_by_tgt_distance_o3d(pre, intra, 2 / ds.shape_scale)
    set_seed(a.seed + c["cid"])
    perts = [core.generate_random_perturbation_matrix(ds) for _ in range(a.runs + 1)]      # [0] = warm-up
    return dict(c, ds=ds, pre=pre, pre_f=pre_f, intra=intra, perts=perts)


def install_fp32():
    from models.NeuralReg import network as N
    _oi = N.NeuralReg.__init__

    def _init_fp32(self, *aa, **kk):
        _oi(self, *aa, **kk)
        self.use_amp = False
    N.NeuralReg.__init__ = _init_fp32
    print("[fp32] NeuralReg use_amp = False ", flush=True)


def main():
    global SEED_BASE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(CONFIGS))
    p.add_argument("--config", default=None, help="upstream yaml (default depends on --dataset)")
    p.add_argument("--variant", default=None, help="comma list of grid_early | grid_only "
                   "(default: grid_early; grid_only for ub100k)")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--seed", type=int, default=12345, help="perturbation seed ")
    p.add_argument("--seed_base", type=int, default=12345, help="optimizer seed base ")
    p.add_argument("--voxel", type=float, default=2.0)
    p.add_argument("--half", type=float, default=0.6)
    p.add_argument("--specimens", default=None, help="e.g. 2,3 (default: spinedepth 2-8, others all)")
    p.add_argument("--levels", default="L1,L2,L3,L4,L5", help="spinedepth only")
    p.add_argument("--cams", default="0,1", help="spinedepth only")
    p.add_argument("--exclude", default="", help="spinedepth only: specimen:level pairs, e.g. 2:L1,3:L2")
    p.add_argument("--anatomies", default=None, help="ubh / ub100k, e.g. fibula,tibia or pelvis")
    p.add_argument("--only", default="", help="comma list of substrings; keep only matching case names")
    p.add_argument("--fp32", action="store_true", help="autocast off (always on for ubh, as in the paper runs)")
    p.add_argument("--score_log", action="store_true", help="log est_score / gt_score of every run")
    p.add_argument("--out", default=None)
    p.add_argument("--max_hours", type=float, default=0, help="stop cleanly after this time (0 = no limit)")
    a = p.parse_args()

    SEED_BASE = a.seed_base
    out = a.out or f"results_{a.dataset}"
    os.makedirs(f"{out}/cases", exist_ok=True)
    if a.fp32 or a.dataset == "ubh":
        install_fp32()
    cfg = core.initialize_runtime(a.config or CONFIGS[a.dataset])
    core.SHOW_REGISTRATION_VISUALIZATION = False
    if a.dataset == "spinedepth":
        from main_SpineDepth import ensure_dataset, DEFAULT_HF_REPO
        ensure_dataset(cfg.get("hf_repo", DEFAULT_HF_REPO))

    a.variant = a.variant or ("grid_only" if a.dataset == "ub100k" else "grid_early")
    variants = [v for v in a.variant.split(",") if v]
    assert all(v in fr.VARIANTS for v in variants), f"bad variant {a.variant}"
    if a.score_log:
        pdg.install_score_logging()
    default_score = (core.SCORE_MODE, core.TRIM_KEEP)

    cases = [c for c in list_cases(a) if not a.only or any(x in c["name"] for x in a.only.split(","))]
    print(f"{a.dataset}: {len(cases)} cases | variants={variants} | voxel={a.voxel} mm | "
          f"runs={a.runs} | score={default_score} | heads={core.NUM_HEADS} | steps={core.NUM_OPTIMIZATION_STEPS}",
          flush=True)
    with open(f"{out}/config.json", "w") as fh:
        json.dump(dict(args=vars(a), score=default_score, heads=core.NUM_HEADS,
                       steps=core.NUM_OPTIMIZATION_STEPS), fh, indent=1)

    fr.install()
    t_start, done = time.time(), 0
    try:
        for i, c in enumerate(cases):
            f = f"{out}/cases/{c['name']}.csv"
            if os.path.exists(f):
                continue
            if a.max_hours and (time.time() - t_start) / 3600 > a.max_hours:
                print("time limit reached; rerun the same command to resume", flush=True)
                break
            if a.dataset == "ubh":                            # as upstream main_UltraBonesHip: pelvis -> plain mean
                core.SCORE_MODE, core.TRIM_KEEP = ("mean", 1.0) if c["level"] == "pelvis" else default_score
            t0 = time.time()
            try:
                case = prepare_case(c, a)
                df = evaluate_case(case, a.runs, a.voxel, a.half, variants)
                df.to_csv(f, index=False)
                del case
            except Exception:
                with open(f"{out}/errors.log", "a") as fh:
                    fh.write(f"{c['name']}\n{traceback.format_exc()}\n")
                print(f"[{i+1}/{len(cases)}] {c['name']} FAILED: {traceback.format_exc().strip().splitlines()[-1][:300]}",
                      flush=True)
                continue
            finally:
                torch.cuda.empty_cache()
            done += 1
            g = df.assign(ok=(df.rte < 4) & (df.rre < 5)).groupby("config")
            rr, tm = g.ok.mean(), g.est_s.mean()
            left = sum(not os.path.exists(f"{out}/cases/{x['name']}.csv") for x in cases[i + 1:])
            eta = (time.time() - t_start) / done * left / 3600
            print(f"[{i+1}/{len(cases)}] {c['name']}: " + " ".join(f"{k}: SR {rr[k]:.2f} {tm[k]:.1f}s" for k in rr.index)
                  + f" | {time.time()-t0:.0f}s | ETA ~{eta:.1f} h", flush=True)
    finally:
        fr.uninstall()


if __name__ == "__main__":
    main()
