# PDG: Precomputed point-cloud Distance Grid for bone surface registration

Code for the PDG method of *Training-Seed Sensitivity in NeuralBoneReg: A Training-Free
Distance-Grid Alternative*.

PDG replaces the trained distance field of NeuralBoneReg with a KD-tree distance lattice, so no network is trained.
It is a plug-in for the [reference implementation](https://github.com/luohwu/NeuralBoneReg-implementation)
(Wu et al., 2026a), which is left untouched.

<p align="center">
  <img src="assets/pipeline.png" alt="Pipeline: NeuralBoneReg (top) and PDG (bottom)" width="850">
</p>

| File | What it does |
|---|---|
| `pdg.py` | Builds the PDG (Sec. 2.2) and optionally logs scores |
| `fastreg.py` | Lattice lookup (Eq. 1), multi-hypothesis optimizer, plateau early stopping (Sec. 2.3, App. A) |
| `run_eval.py` | Runner for SpineDepth, UltraBonesHip and UltraBones100k |

## Results

PDG (2 mm), from the paper. Speedup is relative to the original NeuralBoneReg loop.

| Dataset | SR (%) | Optimization time (s) | Speedup |
|---|---|---|---|
| SpineDepth | 97.1 | 3.95 | 12.35× |
| UltraBonesHip | 92.7 | 4.95 | 21.22× |
| UltraBones100k (no early stop) | 86.3 | 10.25 | 4.98× |

<p align="center">
  <img src="assets/results.png" alt="Registration examples: ground truth, NeuralBoneReg baseline and PDG" width="850">
</p>

Red error values mark failed baseline registrations (preoperative model: orange; intraoperative surface: blue).

## Setup

```bash
git clone https://github.com/luohwu/NeuralBoneReg-implementation.git
cd NeuralBoneReg-implementation
pip install open3d trimesh pyhocon PyMCubes tensorboardX scikit-learn huggingface_hub \
    opencv-python-headless scikit-image scipy pandas tabulate pyyaml
(cd extensions/chamfer_dist && python setup.py install)
cp /path/to/this/repo/{pdg,fastreg,run_eval}.py .
# in every yaml you use: show_registration_visualization: false
```

A CUDA GPU is required (paper timings: NVIDIA T4).


## Usage

```bash
python run_eval.py --dataset spinedepth
python run_eval.py --dataset ubh
python run_eval.py --dataset ub100k          # full T = 1000, no early stop
```

* Voxel size: `--voxel` (default 2 mm). Use a different `--out` for each setting.
* Optimizer seeds: `--seed_base K --out results_seed_K`. Perturbations are fixed by `--seed`.

## Output

Each case writes `<out>/cases/<case>.csv`, one row per registration, with `rte` (mm), `rre` (deg), `cd`, `est_s`,
`steps_run`, `grid_s` and `grid_res`. Success means `rte < 4` and `rre < 5`. `--score_log` adds `est_score` and
`gt_score` (mm). Finished cases are skipped on rerun.