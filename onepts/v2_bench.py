"""Serving benchmark for the protocol-v2 configuration of every dataset (wrapper around r5_bench.py).

Differences to r5_bench.py (same measurement code otherwise):
  * checkpoint = the validation-selected single model of the dataset's v2 configuration (main18_v2.json,
    rule C1): variant, training seed (smallest training-log validation CRPS) and selected arm;
  * paths: released ancestral sampler, batched exact DDPM kernel (20 calls), our deterministic kernel with
    k in {1, 2, 5, 10, 20} denoiser calls, endpoint draw, and the selected arm;
  * peak memory: max_memory_allocated (above the resident model) AND max_memory_reserved per call.
Output: results/d2-fewstep/bench_v2/bench_<dataset>.json
"""
import json, os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fam_ns  # noqa: F401  (NsDiff family, in case a dataset selects it)
import align_eval as AE
import r5_bench as RB
import torch

AE.FAMKEY["NsDiff_nllgx"] = "nsdiff"
MY = AE.MY
SEL = json.load(open(os.path.join(MY, "results", "d2-fewstep", "main18_v2.json")))["tables"]["v2_C1_valCRPS"]
RB.OUT = os.path.join(MY, "results", "d2-fewstep", "bench_v2")
RB.BASE_PATHS = ["anc", "z1-s20", "z0-s20", "z0-s10", "z0-s5", "z0-s2", "z0-s1", "ep"]


def selected(ds):
    r = next(x for x in SEL["rows"] if x["dataset"] == ds and x["metric"] == "crps")
    return r["variant"], r["single_model"]["seed"], r["arm"]


def snap_of(ds, variant, seed):
    r = next(x for x in SEL["rows"] if x["dataset"] == ds and x["metric"] == "crps")
    tree = r["tree"]
    import glob
    c = sorted(glob.glob(os.path.join(MY, "runs", "snap", ds, variant, f"{tree}-s{seed}")))
    return c[0] if c else _SNAP0(ds, variant, seed)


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
    res = torch.cuda.max_memory_reserved(self.dev) / 2 ** 20
    del y
    return wall, gpu, peak, res


def summarize(vals):
    w = [v[0] for v in vals]; g = [v[1] for v in vals]; m = [v[2] for v in vals]; r = [v[3] for v in vals]
    return {"wall_median_ms": 1e3 * statistics.median(w), "gpu_median_ms": 1e3 * statistics.median(g),
            "wall_min_ms": 1e3 * min(w), "wall_max_ms": 1e3 * max(w), "wall_all_ms": [1e3 * x for x in w],
            "peak_mem_mib": max(m), "peak_reserved_mib": max(r), "n": len(w)}


_SNAP0 = RB.snap_of
RB.selected, RB.snap_of, RB.Runner.timed, RB.summarize = selected, snap_of, timed, summarize

if __name__ == "__main__":
    os.makedirs(RB.OUT, exist_ok=True)
    dss = sys.argv[1:] or RB.DS
    for ds in dss:
        fp = os.path.join(RB.OUT, f"bench_{ds}.json")
        if os.path.exists(fp):
            print(f"[V2B] {ds}: exists, skipped", flush=True); continue
        try:
            o = RB.bench(ds, 5, [1, 8, 32, 128])
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[V2B] {ds}: FAILED {e}", flush=True); torch.cuda.empty_cache(); continue
        json.dump(o, open(fp, "w"), indent=1)
