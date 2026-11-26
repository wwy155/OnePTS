# OnePTS: One-Step Sampling of Diffusion-Based Probabilistic Time Series Forecasters

Code for the paper *One-Step Sampling of Diffusion-Based Probabilistic Time Series Forecasters* (VLDB 2027 submission).

OnePTS is a training-free sampler and serving engine for trained diffusion forecasters built on the location–scale noise
model (LSNM): DiffPTS, D3U, RDIT, NsDiff and their DiffPTS-trained variants. Whitening the forecast with the model's own
endpoint statistics, `Z = (Y - f_phi(X)) / sqrt(g_psi(X))`, turns the LSNM forward process into the standard
variance-preserving diffusion, so that the posterior-matched reverse kernel is available in closed form for any step grid.
OnePTS encodes a context window once, folds all `S` sample paths into one batched denoiser call per step and returns a
scenario table of shape `B x S x H x N` on the device.

## Layout

| Path | Content |
|---|---|
| `onepts/zspace.py` | whitened posterior-matched kernel for any sub-grid of `k` steps and stochasticity `eta` |
| `onepts/zanc.py`, `onepts/dpmpp.py` | ancestral reference and DPM-Solver++(2M) in whitened coordinates |
| `onepts/fam.py`, `onepts/fam_ns.py` | adapters for the five LSNM families (estimators, denoiser, reconstruction) |
| `onepts/align_eval*.py`, `onepts/v2_anchor_eval.py` | sampler configurations (step ladder, Latin hypercube / mid-quantile noise, truncated start, mean anchoring, variance matching) and the evaluation harness (CRPS, MSE, QICE, dispersion ratio) |
| `onepts/final_sweep.py`, `onepts/metrics_fast.py`, `onepts/evalkit.py` | moment operators and GPU metrics |
| `onepts/r5_bench.py`, `onepts/v2_bench.py`, `onepts/tail_bench.py` | serving benchmark: per-request latency, throughput, memory, request-stream tail latency |
| `scripts/` | commands that reproduce every column of the main table and the serving numbers |

## Setup

1. Clone the DiffPTS code base (https://github.com/wwy155/DiffPTS) to `third_party/DiffPTS`, or set `DIFFPTS_CODE`.
2. Put the nine benchmark datasets of DiffPTS under `data/` (or set `ONEPTS_DATA`); the loaders download them on first use.
3. Train the forecasters with the DiffPTS scripts (`T = 20`, linear beta from 1e-4 to 0.02, three training seeds) and place
   each checkpoint directory (`model.pth`, `cond_pred_model.pth`, `cond_pred_model_g.pth`, `args.json`) under
   `checkpoints/<dataset>/<family>/seed<k>` (or set `ONEPTS_CKPT_ROOT`).

Tested with Python 3.10, PyTorch 2.5.1 and CUDA 12.1 on an NVIDIA A100-PCIe-40GB.

## Sampler configurations

An arm name encodes a sampler configuration:

```
z<eta>-s<k>[-t<tau1>][-lhs|-q][-vm<lambda>][-ma]
```

`eta` stochasticity (0 = deterministic), `k` denoiser calls, `t<tau1>` truncated start node, `lhs` Latin hypercube initial
noise, `q` mid-quantile initial noise, `vm<lambda>` variance matching, `ma` mean anchoring. `anc` is the DiffPTS ancestral
sampler, `z1-s20` is Algorithm 2 of DiffPTS executed in whitened coordinates.

The configuration of every column of the main table is listed in `scripts/main_table_configs.tsv` and run by
`scripts/reproduce_main_table.sh`.

## Citation

```
@article{onepts2027,
  title   = {One-Step Sampling of Diffusion-Based Probabilistic Time Series Forecasters},
  journal = {Proceedings of the VLDB Endowment},
  year    = {2027}
}
```
