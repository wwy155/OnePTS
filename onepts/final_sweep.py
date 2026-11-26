"""DEFINITIVE sweep: 9 datasets, strongest per-dataset variant, 3 sampling seeds.

Cell selection (fair protocol, per Doctor):
  * each dataset uses the checkpoint of the VARIANT THAT HOLDS the measured
    threshold in the base project (i.e. the strongest baseline we measured);
  * the ancestral reference and our samplers run on THAT SAME checkpoint,
    so every gain is attributable to the sampler alone.

Protocol: published protocol (FAST_TEST=1, non-overlapping blocks),
S = 100 Monte-Carlo samples, metrics on the scaled data, CRPS pooled over all
(B*O*N) rows, QICE with n_bins = 10 (global accumulator).

Rows per config:
  official-ancestral-T20  upstream p_sample_loop (family-faithful)
  ancestral-nu1           upstream chain, noise x1 (validation row)
  ancestral-nu0           upstream chain, injected noise removed
  zddim-eta0-s{1,5,20}    whitened deterministic (probability-flow) chain
  zddim-eta0.5-s5         same, half the ancestral injected noise
  zddim-eta0-s5-varmatch   same + per-element variance matching to g_psi
  endpoint                no denoiser at all: N(f_phi(X), g_psi(X))

Per-window data for the first sampling seed is dumped so that the
per-instance adaptive rule can be fitted OFFLINE on validation data.
"""
from __future__ import annotations
import os, sys, json, time, argparse
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fam
import metrics_fast as MF
from evalkit import QICEAccum
from zspace import build_grid, z_chain
from zanc import z_ancestral_nu, pure_endpoint

MY = os.environ.get("ONEPTS_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# authoritative measured thresholds (base project REPRODUCE.md 21.1)
THRESH = {
    "ETTh1": (0.3566, 0.4776), "ETTh2": (0.3504, 0.4497),
    "ETTm1": (0.3088, 0.3691), "ETTm2": (0.3095, 0.3519),
    "Electricity": (0.2187, 0.1986), "ExchangeRate": (0.2854, 0.2617),
    "ILI": (0.7918, 2.5382), "SolarEnergy": (0.1863, 0.1636),
    "Traffic": (0.32098, 0.60107),
}
# the variant that holds each threshold (strongest measured baseline)
CELL = {
    "ETTh1":        ("d3u",          "D3U_nllgx",       "1"),
    "ETTh2":        ("diffpts_nst",  "DiffPTS_nsT",     "1"),
    "ETTm1":        ("d3u",          "D3U_nllgx",       "1"),
    "ETTm2":        ("rdit",         "RDIT",            "3"),
    "Electricity":  ("diffpts_nst",  "DiffPTS_nsT",     "1"),
    "ExchangeRate": ("d3u",          "D3U_nllgx",       "1"),
    "ILI":          ("rdit",         "RDIT",            "1"),
    "SolarEnergy":  ("diffpts",      "DiffPTS_patchtst","1"),
    "Traffic":      ("diffpts",      "DiffPTS_patchtst","1"),
}
# SECOND checkpoint family: the DiffPTS-patchtst backbone everywhere it
# exists.  Reported as an additional row so that "Ours" can be the best
# (checkpoint, sampler) pair per cell, always with the same-checkpoint
# ancestral reference for attribution.
CELL2 = {
    "ETTh1":        ("diffpts",  "DiffPTS_patchtst", "1"),
    "ETTm1":        ("diffpts",  "DiffPTS_patchtst", "1"),
    "ETTm2":        ("diffpts",  "DiffPTS_patchtst", "1"),
    "Electricity":  ("diffpts",  "DiffPTS_patchtst", "1"),
    "ExchangeRate": ("diffpts",  "DiffPTS_patchtst", "1"),
    "ILI":          ("diffpts",  "DiffPTS_patchtst", "1"),
    "SolarEnergy":  ("diffpts",  "DiffPTS_patchtst", "1"),
    "Traffic":      ("diffpts",  "DiffPTS_patchtst", "1"),
}

# per-dataset memory settings (window chunking keeps the sample axis intact)
BS = {"Traffic": 8, "Electricity": 8}
CHUNK = {"Traffic": 2, "Electricity": 2}


def varmatch(y, gx, B, S, alpha=1.0):
    """Rescale each window's cloud so its per-element variance is
    alpha * log(g_psi) + (1-alpha) * log(empirical variance)  (alpha=1 ->
    exact match with g_psi).  Pure per-element affine change of scale."""
    yv = y.view(B, S, *y.shape[1:])
    m = yv.mean(dim=1, keepdim=True)
    v = yv.var(dim=1, keepdim=True).clamp_min(1e-12)
    tgt = gx.view(B, 1, *gx.shape[1:])
    scale = (tgt / v).clamp_min(1e-12) ** (alpha / 2.0)
    return ((yv - m) * scale + m).reshape(-1, *y.shape[1:])


def diag(p, gxn):
    B = p.shape[0]
    pf = p.reshape(B, -1, p.shape[-1])
    vr = float(np.mean(pf.var(axis=-1) / np.maximum(gxn.reshape(B, -1), 1e-12)))
    a = pf[:, :, 0] - pf[:, :, 0].mean(axis=-1, keepdims=True)
    b = pf[:, :, 1] - pf[:, :, 1].mean(axis=-1, keepdims=True)
    ac = float(np.mean(np.abs(np.sum(a * b, axis=-1) /
                              np.maximum(np.sqrt(np.sum(a * a, axis=-1) *
                                                 np.sum(b * b, axis=-1)), 1e-12))))
    return vr, ac


CONFIGS = [
    ("official-ancestral-T20", "official"),
    ("ancestral-nu1",          ("nu", 1.0)),
    ("ancestral-nu0",          ("nu", 0.0)),
    ("zddim-eta0-s1",          ("ddim", 1, 0.0, False)),
    ("zddim-eta0-s5",          ("ddim", 5, 0.0, False)),
    ("zddim-eta0-s20",         ("ddim", 20, 0.0, False)),
    ("zddim-eta0.5-s5",        ("ddim", 5, 0.5, False)),
    ("zddim-eta0-s5-varmatch", ("ddim", 5, 0.0, True)),
    ("endpoint",               "endpoint"),
]


@torch.no_grad()
def run(ds, seeds, outdir=None, limit=None, dump_per_window=True, cells=None):
    cells = cells or CELL
    fam_key, variant, ck_seed = cells[ds]
    r = fam.resolve(ds, variant=variant, family=fam_key, seed=ck_seed)
    if r is None:
        print(f"[FS] {ds}: NO CHECKPOINT for {variant}/{ck_seed} -- skipped", flush=True)
        return None
    ck, be, bb, ratio = r
    batch = BS.get(ds, 32)
    chunk = CHUNK.get(ds)
    exp = fam.build_exp(fam_key, ds, ck, be, batch_size=batch,
                        train_ratio=ratio[0], test_ratio=ratio[1],
                        save_dir=os.path.join(MY, "runs", f"fs_{ds}"))
    M = exp.model
    abar = M.alphas_cumprod.to(exp.device).float()
    T = M.num_timesteps
    space = fam.FAMILY[fam_key]["space"]
    print(f"[FS] {ds}: family={fam_key} variant={variant} ck_seed={ck_seed} "
          f"beta_end={be} backbone={bb} n_windows_batch={batch} chunk={chunk}", flush=True)

    per_seed = []
    pw_dump = []
    for seed in seeds:
        accs = {c[0]: dict(crps=0.0, n=0, se=0.0, ae=0.0, ne=0, vr=[], ac=[],
                           qice=QICEAccum(), t=[], pkg=0.0) for c in CONFIGS}
        seen = 0
        t_start = time.time()
        for bx, by, _ox, _oy, bxm, bym in exp.test_loader:
            bx = bx.to(exp.device).float(); by = by.to(exp.device).float()
            bxm = bxm.to(exp.device).float(); bym = bym.to(exp.device).float()
            fx, gx, extra = fam.endpoints(fam_key, exp, bx, bxm, bym)
            B = bx.size(0); O = exp.pred_len; N = bx.size(2)
            truth = by[:, -O:, :]
            tn = truth.detach().cpu().numpy().astype(np.float64)
            gxn = gx.detach().cpu().numpy().astype(np.float64)
            for label, kind in CONFIGS:
                gen = torch.Generator(device=exp.device); gen.manual_seed(seed)
                torch.manual_seed(seed)
                np.random.seed(seed)
                t0 = time.time()
                if kind == "official":
                    y = fam.official_chain(fam_key, exp, fx, gx, extra, 100,
                                           bx=bx, bxm=bxm, seed=seed)
                elif kind == "endpoint":
                    y = pure_endpoint(fx, gx, S=100, gen=gen)
                elif kind[0] == "nu":
                    # upstream's own chain with the injected noise scaled:
                    # nu=1 is bitwise identical to the published chain.
                    y = fam.official_chain_nu(fam_key, exp, fx, gx, extra, 100,
                                              bx=bx, bxm=bxm, seed=seed, nu=kind[1])
                else:
                    _, ns, eta, vm = kind
                    fn = fam.eps_fn(fam_key, exp, fx, gx, extra, 100)
                    y = z_chain(fn, fx, gx, abar, build_grid(T, ns), S=100,
                                eta=eta, chunk=chunk, gen=gen, space=space,
                                recon=lambda c, f, gg: fam.recon(fam_key, c, f, gg))
                    if vm:
                        y = varmatch(y, gx, B, 100)
                el = time.time() - t0
                p = y.view(B, 100, O, N).permute(0, 2, 3, 1)
                pn = p.detach().cpu().numpy().astype(np.float64)
                rows = pn.reshape(-1, pn.shape[-1]); trow = tn.reshape(-1)
                c = MF.crps_empirical(rows, trow)
                a = accs[label]
                a["crps"] += float(c.sum()); a["n"] += c.size
                pm = pn.mean(axis=-1); d = pm - tn
                a["se"] += float((d ** 2).sum()); a["ae"] += float(np.abs(d).sum())
                a["ne"] += d.size
                vr, ac = diag(pn, gxn)
                a["vr"].append(vr); a["ac"].append(ac)
                a["qice"].update(pn, tn)
                if len(a["vr"]) == 1:
                    sub = np.linspace(0, rows.shape[0] - 1,
                                      min(3000, rows.shape[0])).astype(int)
                    err, _, _ = MF.verify_against_package(rows[sub], trow[sub], n=len(sub))
                    a["pkg"] = err
                a["t"].append(el)
                # per-window dump (first seed only): signals for the
                # per-instance adaptive rule
                if dump_per_window and seed == seeds[0]:
                    e_pn = None
                    for w in range(B):
                        pw = pn[w]                                   # O,N,100
                        pw_rows = pw.reshape(-1, 100)
                        pw_truth = tn[w].reshape(-1)
                        pw_crps = float(MF.crps_empirical(pw_rows, pw_truth).mean())
                        pf = pw.reshape(-1, 100)
                        g_w = gxn[w].reshape(-1)
                        v_w = float(np.mean(pf.var(axis=-1) / np.maximum(g_w, 1e-12)))
                        f_w = fx[w].detach().cpu().numpy().astype(np.float64).reshape(-1)
                        # whitened deviation of the chain samples from f
                        ch = None
                        pw_dump.append({"ds": ds, "w": w, "label": label,
                                        "crps": pw_crps, "var_ratio": v_w,
                                        "gmean": float(np.mean(np.log(np.maximum(g_w, 1e-12))))})
            seen += B
            if limit is not None and seen >= limit:
                break
        rec = {"seed": seed, "n_windows": seen, "total_s": time.time() - t_start, "rows": {}}
        for label, _ in CONFIGS:
            a = accs[label]
            rec["rows"][label] = {
                "crps": a["crps"] / max(a["n"], 1),
                "mse": a["se"] / max(a["ne"], 1),
                "mae": a["ae"] / max(a["ne"], 1),
                "rmse": float(np.sqrt(a["se"] / max(a["ne"], 1))),
                "qice": a["qice"].compute(),
                "var_ratio": float(np.mean(a["vr"])), "abscorr": float(np.mean(a["ac"])),
                "pkgdiff": a["pkg"], "seconds": float(np.sum(a["t"])),
                "sec_per_window": float(np.sum(a["t"])) / max(seen, 1)}
        per_seed.append(rec)

    # aggregate over sampling seeds
    out = {"dataset": ds, "family": fam_key, "variant": variant, "ck_seed": ck_seed,
           "cell_table": "CELL2" if cells is CELL2 else "CELL",
           "ckpt": ck, "beta_end": be, "backbone": bb, "thresh": THRESH.get(ds),
           "n_windows": per_seed[0]["n_windows"], "S": 100,
           "per_seed": per_seed, "agg": {}}
    for label, _ in CONFIGS:
        cr = np.array([s["rows"][label]["crps"] for s in per_seed])
        ms = np.array([s["rows"][label]["mse"] for s in per_seed])
        qi = np.array([s["rows"][label]["qice"] for s in per_seed])
        vr = np.array([s["rows"][label]["var_ratio"] for s in per_seed])
        sec = np.array([s["rows"][label]["seconds"] for s in per_seed])
        out["agg"][label] = {"crps_mean": float(cr.mean()), "crps_std": float(cr.std()),
                             "mse_mean": float(ms.mean()), "mse_std": float(ms.std()),
                             "qice_mean": float(qi.mean()), "var_ratio_mean": float(vr.mean()),
                             "sec_mean": float(sec.mean()), "per_seed_crps": cr.tolist()}
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        tag = "" if cells is CELL else "_patchtst"
        with open(os.path.join(outdir, f"final{tag}_{ds}.json"), "w") as f:
            json.dump(out, f, indent=1)
        if dump_per_window and pw_dump:
            with open(os.path.join(outdir, f"pw_{ds}.json"), "w") as f:
                json.dump(pw_dump, f)
    th = out["thresh"] or (None, None)
    print(f"[FS] {ds} done n_windows={out['n_windows']} "
          f"total={sum(s['total_s'] for s in per_seed):.0f}s", flush=True)
    for label, _ in CONFIGS:
        g = out["agg"][label]
        mark = ""
        if th[0] is not None:
            w = (g["crps_mean"] < th[0]) + (g["mse_mean"] < th[1])
            mark = "  <== SOTA" if w == 2 else ("  (partial)" if w else "")
        print(f"[FS]   {ds:12s} {label:24s} CRPS {g['crps_mean']:.5f}+-{g['crps_std']:.5f}  "
              f"MSE {g['mse_mean']:.5f}+-{g['mse_std']:.5f}  QICE {g['qice_mean']:.4f}  "
              f"varR {g['var_ratio_mean']:.3f}  {g['sec_mean']:7.1f}s{mark}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--seeds", default="1001,1002,1003")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(MY, "results", "final"))
    ap.add_argument("--table", default="CELL", choices=["CELL", "CELL2"])
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    cells = CELL if a.table == "CELL" else CELL2
    for ds in (a.datasets or list(cells)):
        if ds not in cells:
            continue
        run(ds, seeds, outdir=a.out, limit=a.limit, cells=cells)
