"""Tail latency of single forecast requests (B = 1, S = 100, end to end) for the protocol-v2 checkpoint of
every dataset.  Same Runner, timing code and checkpoints as v2_bench.py; only the number of requests differs.

  * FewStep-PTS rungs k = 0 (endpoint), 1, 2, 3, 5, 10, 20 (deterministic exact kernel); k = 1 and k = 5 with
    R_FAST requests, the other rungs with R_RUNG requests,
  * exact 20-step chain (Alg. 2) with all paths batched per step: R_BAT requests,
  * DiffPTS ancestral sampler: R_ANC requests,
all interleaved in one shuffled request stream after one warm-up request per path.

Output: results/d2-fewstep/tail/tail_<dataset>.json with every per-request wall/GPU time (ms) and p50/p90/p99/max,
plus a snapshot of the processes that share the GPU before and after the stream.
Usage : CUDA_VISIBLE_DEVICES=<gpu> python3 tail_bench.py [datasets...]
"""
import json, os, random, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v2_bench  # noqa: F401  (patches r5_bench with the protocol-v2 checkpoint selection and timing)
import r5_bench as RB
import torch

R_FAST, R_RUNG, R_BAT, R_ANC = 1000, 300, 200, 20
# every rung of the step ladder {0,1,2,3,5,10,20}; k = 1 and k = 5 with more requests for the 99th percentile
PATHS = {"ep": R_RUNG, "z0-s1": R_FAST, "z0-s2": R_RUNG, "z0-s3": R_RUNG, "z0-s5": R_FAST, "z0-s10": R_RUNG,
         "z0-s20": R_RUNG, "z1-s20": R_BAT, "anc": R_ANC}
RB.BASE_PATHS = [p for p in PATHS]                     # Runner parses exactly these paths
OUT = os.path.join(RB.MY if hasattr(RB, "MY") else v2_bench.MY, "results", "d2-fewstep", "tail")


def pct(w):
    a = np.asarray(w, float)
    return {"n": int(a.size), "p50_ms": float(np.percentile(a, 50)), "p90_ms": float(np.percentile(a, 90)),
            "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max()), "mean_ms": float(a.mean()),
            "min_ms": float(a.min())}


def gpu_snapshot():
    try:
        return RB.gpu_state()
    except Exception as e:  # informational only
        return {"error": str(e)}


def run(ds):
    t0 = time.time()
    r = RB.Runner(ds)
    before = gpu_snapshot()
    for p in PATHS:                                   # warm-up
        r.timed(p, 1, "e2e", 0)
    order = [p for p, n in PATHS.items() for _ in range(n)]
    random.Random(2027).shuffle(order)
    wall = {p: [] for p in PATHS}
    gpu = {p: [] for p in PATHS}
    peak = {p: 0.0 for p in PATHS}
    for i, p in enumerate(order):
        v = r.timed(p, 1, "e2e", i + 1)
        wall[p].append(1e3 * v[0])
        gpu[p].append(1e3 * v[1])
        peak[p] = max(peak[p], float(v[2]))
    out = {"dataset": ds, "variant": r.variant, "ck_seed": r.seed, "n_vars": r.n_vars, "S": 100, "B": 1,
           "device_name": torch.cuda.get_device_name(r.dev), "torch": torch.__version__,
           "requests": dict(PATHS), "stream_seed": 2027,
           "gpu_state_before": before, "gpu_state_after": gpu_snapshot(),
           "stats": {p: pct(w) for p, w in wall.items()}, "stats_gpu": {p: pct(w) for p, w in gpu.items()},
           "peak_mem_mib": peak, "wall_ms": wall, "gpu_ms": gpu, "seconds": time.time() - t0}
    s = out["stats"]
    print(f"[TAIL] {ds} N={r.n_vars} " + "  ".join(
        f"{p}: p50={s[p]['p50_ms']:.2f} p99={s[p]['p99_ms']:.2f} max={s[p]['max_ms']:.2f}" for p in PATHS), flush=True)
    del r
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for ds in (sys.argv[1:] or RB.DS):
        fp = os.path.join(OUT, f"tail_{ds}.json")
        if os.path.exists(fp):
            print(f"[TAIL] {ds}: exists, skipped", flush=True)
            continue
        try:
            o = run(ds)
        except Exception as e:  # keep the remaining datasets running
            import traceback
            traceback.print_exc()
            print(f"[TAIL] {ds}: FAILED {e}", flush=True)
            torch.cuda.empty_cache()
            continue
        json.dump(o, open(fp, "w"), indent=1)
