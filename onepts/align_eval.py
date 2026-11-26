"""Same-family aligned re-evaluation with validation-based selection.

Doctor task (2026-11-19, P0/P1/P2):
  * evaluate every valid checkpoint of the variant that is in the SAME family
    as each cell's v2 threshold row (thresholds_FROZEN_v2.tsv), plus the
    variants used so far, on BOTH the validation and the test split;
  * arms: the upstream ancestral chain (nu=1, bitwise the official sampler),
    the same chain with its injected noise scaled by nu, the whitened exact
    kernel (eta, k), its variance-matched and stratified (Latin-hypercube)
    initial-noise variants, DPM-Solver++(2M) and the learned endpoint
    (iid / LHS / mid-quantile);
  * every arm x 3 sampling seeds; metrics computed on the GPU with exactly
    the estimators of final_sweep.py (empirical CRPS pooled over all B*O*N
    rows, MSE of the sample mean, QICE with 10 bins, dispersion ratio);
  * selection happens later (align_report.py) on the VALIDATION split only.

Seeding replicates final_sweep.py (generator, torch and numpy re-seeded with
the sampling seed for every batch and arm).  Self-test on the unchanged
ETTm1/D3U_nllgx/seed1 checkpoint: the test-split rows anc, nu0, z0-s{1,5,20},
z0-s5-vm1 and ep reproduce results/final/final_ETTm1.json to <= 1.1e-16 in
CRPS, MSE and QICE.  Rows with eta > 0 differ, because zspace.py's DDIM noise
level was corrected (09:29 CST) after the final sweep (07:53 CST); this file
follows the corrected formula.

Checkpoints are SNAPSHOTTED (the three .pth files and args.json are copied to
runs/snap/...) before evaluation, because the base project re-trains run
directories in place (Traffic/DiffPTS_patchtst/seed1 was overwritten on
2026-11-19 20:06 CST).  The sha256 of every snapshotted file is stored.
"""
from __future__ import annotations
import os, sys, json, time, math, argparse, hashlib, shutil
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fam
from zspace import build_grid, deltas_of
from zanc import pure_endpoint
from dpmpp import z_dpmpp2m
from final_sweep import varmatch

MY = fam.MY
S = 100
FAMKEY = {"DiffPTS_patchtst": "diffpts", "DiffPTS_nsT": "diffpts_nst",
          "D3U_nllgx": "d3u", "RDIT": "rdit"}
BIG = {"Electricity": (8, 2), "Traffic": (8, 2)}      # (batch, window chunk)

STD = ["anc", "nu0",
       "z0-s1", "z0-s2", "z0-s3", "z0-s5", "z0-s10", "z0-s20",
       "z0.5-s5", "z1-s5", "z1-s20",
       "z0-s1-vm1", "z0-s5-vm1", "dpm-s5",
       "z0-s1-lhs", "z0-s3-lhs", "z0-s5-lhs", "z0-s20-lhs",
       "ep", "ep-lhs", "ep-q"]
EXT = STD + ["nu0.15", "nu0.25", "nu0.35", "nu0.5", "nu0.7",
             "z0.25-s2", "z0.25-s3", "z0.25-s5", "z0.25-s10", "z0.25-s20",
             "z0.5-s2", "z0.5-s3", "z0.5-s10", "z0.5-s20",
             "z0.75-s2", "z0.75-s3", "z0.75-s5", "z0.75-s10", "z0.75-s20",
             "z1-s2", "z1-s3", "z1-s10",
             "z0-s2-lhs", "z0-s10-lhs",
             "z0-s1-vm0.5", "z0-s3-vm1", "z0-s5-vm0.5",
             "z0-s1-lhs-vm1", "z0-s5-lhs-vm1",
             "dpm-s3", "dpm-s10"]
ARMSETS = {"std": STD, "ext": EXT}


def parse(arm):
    if arm == "anc":
        return dict(kind="nu", nu=1.0, official=True)
    if arm.startswith("nu"):
        return dict(kind="nu", nu=float(arm[2:]), official=False)
    if arm in ("ep", "ep-lhs", "ep-q"):
        return dict(kind="ep", init={"ep": "iid", "ep-lhs": "lhs", "ep-q": "mid"}[arm])
    if arm.startswith("dpm-s"):
        return dict(kind="dpm", k=int(arm[5:]))
    parts = arm.split("-")
    d = dict(kind="z", eta=float(parts[0][1:]), k=int(parts[1][1:]), init="iid", vm=None)
    for p in parts[2:]:
        if p == "lhs":
            d["init"] = "lhs"
        elif p.startswith("vm"):
            d["vm"] = float(p[2:])
    return d


def init_noise(shape, b, gen, mode, device, dtype):
    """Initial whitened noise for b windows x S paths, rows ordered w*S+s.

    iid : standard Gaussian (identical to zspace.z_chain / zanc.pure_endpoint)
    lhs : Latin hypercube over the S paths, independently for every element
          (random stratum permutation + uniform jitter): every single path is
          an exact N(0, I) draw, the S paths of an element are stratified.
    mid : the same with the jitter fixed at the stratum mid-point.
    """
    if mode == "iid":
        return torch.randn(shape, device=device, dtype=dtype, generator=gen)
    M, O, N = shape
    u_shape = (b, S, O, N)
    perm = torch.argsort(torch.rand(u_shape, device=device, generator=gen), dim=1).to(dtype)
    jit = 0.5 if mode == "mid" else torch.rand(u_shape, device=device, dtype=dtype, generator=gen)
    u = ((perm + jit) / S).clamp(1e-7, 1.0 - 1e-7)
    return (math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)).reshape(M, O, N)


@torch.no_grad()
def whitened(fam_key, exp, fx, gx, extra, abar, T, space, arm, gen, chunk):
    """Exact whitened kernel (copy of zspace.z_chain with a pluggable initial
    noise and per-chunk eps_fn), or DPM-Solver++(2M)."""
    B = fx.shape[0]
    dev = fx.device
    nodes = build_grid(T, arm["k"])
    deltas = deltas_of(nodes)
    rec = lambda c, f, g: fam.recon(fam_key, c, f, g)
    step = chunk if (chunk and chunk < B) else B
    outs = []
    for w0 in range(0, B, step):
        w1 = min(w0 + step, B)
        b = w1 - w0
        f, g = fx[w0:w1], gx[w0:w1]
        ex = extra[w0:w1] if extra is not None else None
        fn = fam.eps_fn(fam_key, exp, f, g, ex, S)
        if arm["kind"] == "dpm":
            outs.append(z_dpmpp2m(fn, f, g, abar, nodes, S=S, gen=gen, space=space,
                                  recon=rec, chunk=None))
            continue
        f_t = f.repeat_interleave(S, dim=0)
        g_t = g.repeat_interleave(S, dim=0)
        z = init_noise(f_t.shape, b, gen, arm["init"], dev, f.dtype)
        eta = arm["eta"]
        for k, n_cur in enumerate(nodes):
            a_cur = float(abar[n_cur])
            y_t = torch.sqrt(g_t) * z if space == "residual" else f_t + torch.sqrt(g_t) * z
            tt = torch.tensor([n_cur], device=dev, dtype=torch.long)
            dd = torch.tensor([deltas[k]], device=dev, dtype=torch.long)
            eps = fn(y_t, f_t, g_t, tt, dd)
            z0 = (z - math.sqrt(max(1.0 - a_cur, 0.0)) * eps) / math.sqrt(a_cur)
            if k == len(nodes) - 1:
                z = z0
            else:
                a_nxt = float(abar[nodes[k + 1]])
                if eta > 0.0:
                    sig = eta * math.sqrt(max((1.0 - a_nxt) / max(1.0 - a_cur, 1e-12), 0.0)) \
                        * math.sqrt(max(1.0 - a_cur / a_nxt, 0.0))
                    var = max(1.0 - a_nxt - sig * sig, 0.0)
                else:
                    var, sig = max(1.0 - a_nxt, 0.0), 0.0
                z = math.sqrt(a_nxt) * z0 + math.sqrt(var) * eps
                if sig > 0.0:
                    z = z + sig * torch.randn(z.shape, device=dev, dtype=z.dtype, generator=gen)
        outs.append(rec(torch.sqrt(g_t) * z, f_t, g_t))
    y = torch.cat(outs, dim=0)
    if arm.get("vm"):
        y = varmatch(y, gx, B, S, alpha=arm["vm"])
    return y


@torch.no_grad()
def run_arm(arm, fam_key, exp, fx, gx, extra, bx, bxm, abar, T, space, seed, gen, chunk):
    if arm["kind"] == "nu":
        if arm["official"]:
            return fam.official_chain(fam_key, exp, fx, gx, extra, S, bx=bx, bxm=bxm, seed=seed)
        return fam.official_chain_nu(fam_key, exp, fx, gx, extra, S, bx=bx, bxm=bxm,
                                     seed=seed, nu=arm["nu"])
    if arm["kind"] == "ep":
        if arm["init"] == "iid":
            return pure_endpoint(fx, gx, S=S, gen=gen)
        f_t = fx.repeat_interleave(S, dim=0)
        g_t = gx.repeat_interleave(S, dim=0)
        z = init_noise(f_t.shape, fx.shape[0], gen, arm["init"], fx.device, fx.dtype)
        return f_t + torch.sqrt(g_t) * z
    return whitened(fam_key, exp, fx, gx, extra, abar, T, space, arm, gen, chunk)


class Acc:
    """Metric accumulator with the semantics of final_sweep.py."""
    QPOS = np.arange(11) * 0.1 * (S - 1)            # numpy 'linear' percentile positions

    def __init__(self):
        self.crps = 0.0; self.n = 0; self.se = 0.0; self.ne = 0
        self.vr = 0.0; self.nv = 0
        self.qc = np.zeros(10, dtype=np.float64)
        self.pw = []

    @torch.no_grad()
    def update(self, y, truth, gx, B, O, N, mchunk):
        yv = y.view(B, S, O, N)
        lo = torch.tensor(np.floor(self.QPOS).astype(np.int64), device=y.device)
        fr = torch.tensor(self.QPOS - np.floor(self.QPOS), device=y.device, dtype=torch.float64)
        hi = torch.clamp(lo + 1, max=S - 1)
        k = torch.arange(1, S + 1, device=y.device, dtype=torch.float64)
        for w0 in range(0, B, mchunk):
            w1 = min(w0 + mchunk, B)
            p = yv[w0:w1].permute(0, 2, 3, 1).double()          # b,O,N,S
            t = truth[w0:w1].double()
            x, _ = torch.sort(p, dim=-1)
            s1 = (x - t.unsqueeze(-1)).abs().sum(dim=-1)
            c = torch.cumsum(x, dim=-1) - x
            s2 = 2.0 * ((k - 1.0) * x - c).sum(dim=-1)
            cr = s1 / S - s2 / (2.0 * S * S)                     # b,O,N
            self.crps += float(cr.sum()); self.n += cr.numel()
            self.pw += cr.mean(dim=(1, 2)).tolist()
            m = p.mean(dim=-1)
            self.se += float(((m - t) ** 2).sum()); self.ne += m.numel()
            v = p.var(dim=-1, unbiased=False)
            self.vr += float((v / gx[w0:w1].double().clamp_min(1e-12)).sum()); self.nv += v.numel()
            yq = x[..., lo] + fr * (x[..., hi] - x[..., lo])     # b,O,N,11
            bcount = ((t.unsqueeze(-1) - yq) > 0).sum(dim=-1).reshape(-1)
            cnt = torch.bincount(bcount, minlength=12).double().cpu().numpy()
            cnt[1] += cnt[0]; cnt[10] += cnt[11]
            self.qc += cnt[1:11]
            del p, x, c, cr, yq

    def result(self):
        ratio = self.qc / max(self.qc.sum(), 1.0)
        return {"crps": self.crps / max(self.n, 1), "mse": self.se / max(self.ne, 1),
                "qice": float(np.abs(0.1 - ratio).mean()), "vr": self.vr / max(self.nv, 1),
                "pw": self.pw}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def snapshot(run_dir, dst):
    """Copy the checkpoint files once; return the dir to load from + hashes."""
    files = ("model.pth", "cond_pred_model.pth", "cond_pred_model_g.pth", "args.json")
    os.makedirs(dst, exist_ok=True)
    marker = os.path.join(dst, "SOURCE.json")
    if not os.path.exists(marker):
        for f in files:
            if os.path.exists(os.path.join(run_dir, f)):
                shutil.copy2(os.path.join(run_dir, f), os.path.join(dst, f))
        info = {"run_dir": run_dir, "copied_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "src_mtime": {f: os.path.getmtime(os.path.join(run_dir, f))
                              for f in files if os.path.exists(os.path.join(run_dir, f))},
                "sha256": {f: sha(os.path.join(dst, f)) for f in files
                           if os.path.exists(os.path.join(dst, f))}}
        json.dump(info, open(marker, "w"), indent=1)
    return json.load(open(marker))


@torch.no_grad()
def evaluate(item, sseeds, outdir):
    ds, variant, tree, ck_seed = item["ds"], item["variant"], item["tree"], str(item["seed"])
    tag = f"al_{ds}_{variant}_{tree}_s{ck_seed}"
    fp = os.path.join(outdir, tag + ".json")
    if os.path.exists(fp):
        print(f"[AL] {tag}: exists, skipped", flush=True)
        return
    fam_key = FAMKEY[variant]
    arms = ARMSETS[item.get("arms", "std")]
    snap_dir = os.path.join(MY, "runs", "snap", ds, variant, f"{tree}-s{ck_seed}")
    info = snapshot(item["run_dir"], snap_dir)
    args = json.load(open(os.path.join(snap_dir, "args.json")))
    be = args.get("beta_end", 0.02)
    batch, chunk = BIG.get(ds, (32, None))
    ratio = fam.RATIO.get(ds, (None, None))
    exp = fam.build_exp(fam_key, ds, snap_dir, be, batch_size=batch,
                        train_ratio=ratio[0], test_ratio=ratio[1],
                        save_dir=os.path.join(MY, "runs", f"al_tmp_{ds}"))
    M = exp.model
    abar = M.alphas_cumprod.to(exp.device).float()
    T = M.num_timesteps
    space = fam.FAMILY[fam_key]["space"]
    mchunk = 2 if ds in BIG else 32
    print(f"[AL] {tag}: family={fam_key} beta_end={be} batch={batch} chunk={chunk} "
          f"arms={len(arms)} T={T}", flush=True)
    parsed = {a: parse(a) for a in arms}
    acc = {a: {sp: [Acc() for _ in sseeds] for sp in ("val", "test")} for a in arms}
    sec = {a: 0.0 for a in arms}
    nwin = {}
    t_all = time.time()
    for sp, loader in (("val", exp.val_loader), ("test", exp.test_loader)):
        seen = 0
        for bx, by, _ox, _oy, bxm, bym in loader:
            bx = bx.to(exp.device).float(); by = by.to(exp.device).float()
            bxm = bxm.to(exp.device).float(); bym = bym.to(exp.device).float()
            fx, gx, extra = fam.endpoints(fam_key, exp, bx, bxm, bym)
            B = bx.size(0); O = exp.pred_len; N = bx.size(2)
            truth = by[:, -O:, :]
            for a in arms:
                for si, seed in enumerate(sseeds):
                    gen = torch.Generator(device=exp.device); gen.manual_seed(seed)
                    torch.manual_seed(seed); np.random.seed(seed)
                    t0 = time.time()
                    y = run_arm(parsed[a], fam_key, exp, fx, gx, extra, bx, bxm,
                                abar, T, space, seed, gen, chunk)
                    torch.cuda.synchronize(exp.device)
                    sec[a] += time.time() - t0
                    acc[a][sp][si].update(y, truth, gx, B, O, N, mchunk)
                    del y
            seen += B
        nwin[sp] = seen
        torch.cuda.empty_cache()
    out = {"dataset": ds, "variant": variant, "family": fam_key, "tree": tree,
           "ck_seed": ck_seed, "run_dir": item["run_dir"], "snap_dir": snap_dir,
           "snapshot": info, "valid_note": item.get("note", ""), "beta_end": be,
           "backbone": args.get("cond_backbone"), "batch": batch, "chunk": chunk,
           "sseeds": sseeds, "arms": arms, "n_windows": nwin, "S": S,
           "seconds_total": time.time() - t_all, "res": {}}
    for a in arms:
        out["res"][a] = {}
        for sp in ("val", "test"):
            rr = [x.result() for x in acc[a][sp]]
            out["res"][a][sp] = {m: [r[m] for r in rr] for m in ("crps", "mse", "qice", "vr")}
            out["res"][a][sp]["pw"] = [r["pw"] for r in rr]
        out["res"][a]["sec"] = sec[a]
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(fp, "w"))
    r = out["res"]
    line = " ".join(f"{a}={np.mean(r[a]['test']['crps']):.4f}" for a in ("anc", "z0-s5", "z0-s5-lhs", "ep") if a in r)
    print(f"[AL] {tag}: done {out['seconds_total']:.0f}s n={nwin} test-CRPS {line}", flush=True)
    del exp
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--lane", required=True)
    ap.add_argument("--sseeds", default="1001,1002,1003")
    ap.add_argument("--out", default=os.path.join(MY, "results", "align"))
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)          # fam.build_exp() chdir()s into the code tree
    plan = json.load(open(os.path.abspath(a.plan)))
    sseeds = [int(s) for s in a.sseeds.split(",")]
    for item in plan[a.lane]:
        try:
            evaluate(item, sseeds, a.out)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[AL] {item['ds']} {item['variant']} {item['tree']} s{item['seed']}: FAILED {e}", flush=True)
            torch.cuda.empty_cache()
