"""Serving benchmark on all nine datasets (latency, throughput, scaling in d).

For every dataset the checkpoint is the one selected for the CRPS cell of the
main table (validation-selected variant and training seed, results/v4/
p123_v4_own3.json); its snapshot under runs/snap/ is loaded.  Every path below
runs on that SAME checkpoint with the SAME endpoint estimators and S = 100
sample paths; only the reverse chain differs.  The code that is timed is the
code that produced the accuracy numbers (align_eval.run_arm and the arm
grammar of align_eval2/3).

Paths
  anc        upstream ancestral sampler as released (p_sample_loop, the S
             sample paths are drawn one after another, T = 20 steps each)
  z1-s20     whitened exact DDPM kernel, all S paths batched, 20 denoiser calls
             (same parallelism as our sampler: isolates the step count)
  z0-s20 / z0-s5 / z0-s1   whitened deterministic kernel, 20 / 5 / 1 denoiser calls
  ep         endpoint draw N(f, g), no denoiser call
  sel        the validation-selected arm of the dataset's CRPS cell

Protocol A  one window per request (batch 1).  Two timing scopes:
            e2e   = endpoint estimators f_phi/g_psi on the raw window + chain
            chain = chain only (estimators precomputed)
Protocol B  B windows per call, B in {1, 8, 32, 128}, scope e2e.

Measurement: one warm-up call per (path, scope, batch); then `rounds` calls of
every (path, scope) in ONE random interleaved order; torch.cuda.synchronize
before and after each call; wall clock (perf_counter) and CUDA events both
recorded; medians reported together with all raw values; peak allocated GPU
memory per call.  The GPU occupancy (other processes on the same physical
GPU) is recorded before every dataset.  Window chunking inside the chain is
chosen as max(1, 90000 // (S * n_vars)) windows (memory bound; the same rule on
every path that accepts it).

Output: results/d2-fewstep/bench/bench_<dataset>.json
Usage : CUDA_VISIBLE_DEVICES=<gpu> python3 r5_bench.py [datasets...] [--rounds 5]
"""
from __future__ import annotations
import os, sys, json, time, random, statistics, argparse, glob, subprocess
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fam
import align_eval as AE
import align_eval2  # noqa: F401  (arm grammar: -q, -t<t0>)
import align_eval3  # noqa: F401

MY = fam.MY
OUT = os.environ.get("R5B_OUT", os.path.join(MY, "results", "d2-fewstep", "bench"))
DS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity", "ExchangeRate", "ILI", "SolarEnergy", "Traffic"]
BASE_PATHS = ["anc", "z1-s20", "z0-s20", "z0-s5", "z0-s1", "ep"]
FAMKEY = AE.FAMKEY


def selected(ds):
    P = json.load(open(os.path.join(MY, "results", "v4", "p123_v4_own3.json")))
    for c in P["mergeown"]["cells"]:
        if c["cell"] == f"{ds} crps":
            return c["variant"], str(c["sel_seed"]), c["arm"]
    raise KeyError(ds)


def snap_of(ds, variant, seed):
    cands = sorted(glob.glob(os.path.join(MY, "runs", "snap", ds, variant, f"*-s{seed}")))
    pref = [c for c in cands if os.path.basename(c).startswith(("matrix", "ili_seeds"))]
    return (pref or cands)[0]


def gpu_state():
    phys = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        uuid = subprocess.run(["nvidia-smi", "-i", phys, "--query-gpu=uuid,memory.used,utilization.gpu",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        u, mem, util = [x.strip() for x in uuid.split(",")]
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        others = [l.strip() for l in apps.splitlines() if l.startswith(u) and
                  int(l.split(",")[1]) != os.getpid()]
        return {"physical_gpu": phys, "memory_used_mib": int(mem), "util_pct": int(util),
                "other_processes": others}
    except Exception as e:
        return {"physical_gpu": phys, "error": str(e)}


def windows(exp, need):
    xs, ms, ys = [], [], []
    for loader in (exp.test_loader, exp.val_loader):
        for bx, by, _ox, _oy, bxm, bym in loader:
            xs.append(bx); ms.append(bxm); ys.append(bym)
            if sum(x.size(0) for x in xs) >= need:
                break
        if sum(x.size(0) for x in xs) >= need:
            break
    bx, bxm, bym = torch.cat(xs), torch.cat(ms), torch.cat(ys)
    if bx.size(0) < need:                                   # tile (few-window datasets)
        rep = int(np.ceil(need / bx.size(0)))
        bx, bxm, bym = (z.repeat(rep, 1, 1) for z in (bx, bxm, bym))
    return bx[:need], bxm[:need], bym[:need], int(sum(x.size(0) for x in xs))


class Runner:
    def __init__(self, ds):
        self.ds = ds
        self.variant, self.seed, self.sel_arm = selected(ds)
        self.fam_key = FAMKEY[self.variant]
        self.snap = snap_of(ds, self.variant, self.seed)
        args = json.load(open(os.path.join(self.snap, "args.json")))
        be = args.get("beta_end", 0.02)
        ratio = fam.RATIO.get(ds, (None, None))
        self.exp = fam.build_exp(self.fam_key, ds, self.snap, be, batch_size=AE.BIG.get(ds, (32, None))[0],
                                 train_ratio=ratio[0], test_ratio=ratio[1],
                                 save_dir=os.path.join(MY, "runs", f"r5b_{ds}"))
        M = self.exp.model
        self.abar = M.alphas_cumprod.to(self.exp.device).float()
        self.T = M.num_timesteps
        self.space = fam.FAMILY[self.fam_key]["space"]
        self.dev = self.exp.device
        bx, bxm, bym, self.n_real = windows(self.exp, 128)
        self.bx, self.bxm, self.bym = (z.to(self.dev).float() for z in (bx, bxm, bym))
        self.n_vars = int(self.bx.size(-1))
        self.chunk_w = max(1, 90000 // (AE.S * self.n_vars))
        self.paths = list(BASE_PATHS) + ([self.sel_arm] if self.sel_arm not in BASE_PATHS else [])
        self.parsed = {p: AE.parse(p) for p in self.paths}

    @torch.no_grad()
    def call(self, path, B, scope, k, pre=None):
        bx, bxm, bym = self.bx[:B], self.bxm[:B], self.bym[:B]
        if scope == "chain" and pre is not None:
            fx, gx, extra = pre
        else:
            fx, gx, extra = fam.endpoints(self.fam_key, self.exp, bx, bxm, bym)
        gen = torch.Generator(device=self.dev); gen.manual_seed(1234 + k)
        torch.manual_seed(1234 + k)
        chunk = self.chunk_w if self.chunk_w < B else None
        return AE.run_arm(self.parsed[path], self.fam_key, self.exp, fx, gx, extra, bx, bxm,
                          self.abar, self.T, self.space, 1234 + k, gen, chunk)

    def timed(self, path, B, scope, k, pre=None):
        torch.cuda.synchronize(self.dev)
        base = torch.cuda.memory_allocated(self.dev)
        torch.cuda.reset_peak_memory_stats(self.dev)
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter(); e0.record()
        y = self.call(path, B, scope, k, pre)
        e1.record(); torch.cuda.synchronize(self.dev)
        wall = time.perf_counter() - t0
        gpu = e0.elapsed_time(e1) / 1000.0
        peak = (torch.cuda.max_memory_allocated(self.dev) - base) / 2 ** 20
        del y
        return wall, gpu, peak


def summarize(vals):
    w = [v[0] for v in vals]; g = [v[1] for v in vals]; m = [v[2] for v in vals]
    return {"wall_median_ms": 1e3 * statistics.median(w), "gpu_median_ms": 1e3 * statistics.median(g),
            "wall_min_ms": 1e3 * min(w), "wall_max_ms": 1e3 * max(w),
            "wall_all_ms": [1e3 * x for x in w], "peak_mem_mib": max(m), "n": len(w)}


def bench(ds, rounds, batches):
    t_start = time.time()
    r = Runner(ds)
    out = {"dataset": ds, "variant": r.variant, "ck_seed": r.seed, "snapshot": r.snap,
           "family": r.fam_key, "selected_crps_arm": r.sel_arm, "n_vars": r.n_vars,
           "pred_len": int(r.exp.pred_len), "context": int(r.bx.size(1)), "S": AE.S, "T": r.T,
           "rounds": rounds, "chunk_windows": r.chunk_w, "n_real_windows_loaded": r.n_real,
           "gpu_state_before": gpu_state(), "torch": torch.__version__,
           "device_name": torch.cuda.get_device_name(r.dev), "protocolA": {}, "protocolB": {}}
    # ---------------- Protocol A (batch 1, e2e + chain) ----------------
    pre = fam.endpoints(r.fam_key, r.exp, r.bx[:1], r.bxm[:1], r.bym[:1])
    jobs = [(p, s) for p in r.paths for s in ("e2e", "chain")]
    for p, s in jobs:                                           # warm-up
        r.timed(p, 1, s, 0, pre)
    order = [j for j in jobs for _ in range(rounds)]
    random.Random(7).shuffle(order)
    res = {j: [] for j in jobs}
    for i, (p, s) in enumerate(order):
        res[(p, s)].append(r.timed(p, 1, s, i + 1, pre))
    for (p, s), v in res.items():
        out["protocolA"].setdefault(p, {})[s] = summarize(v)
    a = out["protocolA"]
    print(f"[R5B] {ds} d={r.n_vars} A e2e ms: " + ", ".join(
        f"{p}={a[p]['e2e']['wall_median_ms']:.2f}" for p in r.paths), flush=True)
    # ---------------- Protocol B (batch sweep, e2e) ----------------
    for B in batches:
        key = f"batch{B}"
        out["protocolB"][key] = {}
        ok = []
        for p in r.paths:                                       # warm-up / OOM probe
            try:
                r.timed(p, B, "e2e", 0)
                ok.append(p)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                out["protocolB"][key][p] = {"status": "OOM"}
        order = [p for p in ok for _ in range(rounds)]
        random.Random(11 + B).shuffle(order)
        res = {p: [] for p in ok}
        for i, p in enumerate(order):
            res[p].append(r.timed(p, B, "e2e", i + 1))
        for p in ok:
            s = summarize(res[p])
            s["batch"] = B
            s["samples_per_s"] = B * AE.S / (s["wall_median_ms"] / 1e3)
            s["windows_per_s"] = B / (s["wall_median_ms"] / 1e3)
            out["protocolB"][key][p] = s
        anc = out["protocolB"][key].get("anc", {}).get("samples_per_s")
        for p in ok:
            if anc:
                out["protocolB"][key][p]["throughput_ratio_vs_anc"] = out["protocolB"][key][p]["samples_per_s"] / anc
        print(f"[R5B] {ds} B={B} samples/s: " + ", ".join(
            f"{p}={out['protocolB'][key][p].get('samples_per_s', float('nan')):.0f}" for p in r.paths), flush=True)
        torch.cuda.empty_cache()
    out["gpu_state_after"] = gpu_state()
    out["seconds"] = time.time() - t_start
    del r
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--batches", default="1,8,32,128")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    batches = [int(b) for b in a.batches.split(",")]
    for ds in (a.datasets or DS):
        fp = os.path.join(OUT, f"bench_{ds}.json")
        if os.path.exists(fp):
            print(f"[R5B] {ds}: exists, skipped", flush=True)
            continue
        try:
            o = bench(ds, a.rounds, batches)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[R5B] {ds}: FAILED {e}", flush=True)
            torch.cuda.empty_cache()
            continue
        json.dump(o, open(fp, "w"), indent=1)
