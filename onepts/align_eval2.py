"""Follow-up arms for the P1 cells (ECL crps, ETTh2 crps, Traffic crps).

Two inference-time families that align_eval.py does not cover:

  z{eta}-s{k}-q       quantile (mid-point stratified) initial noise: for every
                      forecast element the S initial values are the mid-point
                      quantiles Phi^-1((i - 1/2)/S) of N(0, 1), in an
                      independent random order per element.
  z{eta}-s{k}-t{t0}   truncated start: the exact kernel runs from node t0
                      (< T - 1) down to 0, starting from z ~ N(0, I).  This is
                      valid because the whitened marginal is N(0, I) at every
                      t when the learned endpoint is calibrated
                      (Proposition 3.1); t0 interpolates between the endpoint
                      (t0 -> 0) and the full chain (t0 = T - 1).  It is the
                      inference-time counterpart of a smaller beta_end, which
                      cannot be changed at inference without retraining.

Seeding, metrics, checkpoint snapshots and the output format are those of
align_eval.py (imported, not copied).  Outputs go to results/align_p1/ and are
merged with results/align/ by align_report.py (same checkpoint tag).  The
anchors z0-s5 and ep are recomputed and must equal the align_eval.py values.
"""
import os, sys, json, math, argparse
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import align_eval as AE
import fam
from zspace import build_grid, deltas_of

P1 = (["z0-s5", "ep"]
      + [f"z0-s{k}-q" for k in (1, 3, 5, 10, 20)]
      + [f"z0-s1-t{t}" for t in (1, 3, 6, 10, 15)]
      + [f"z0-s3-t{t}" for t in (3, 6, 10, 15)]
      + [f"z0-s1-t{t}-lhs" for t in (1, 3, 6, 10, 15)]
      + [f"z0-s3-t{t}-lhs" for t in (6, 10, 15)]
      + [f"z0-s1-t{t}-q" for t in (3, 6, 10)]
      + ["z0.25-s5-lhs", "z0.5-s5-lhs", "z1-s5-lhs", "z0-s10-lhs-vm0.5"])
AE.ARMSETS["p1"] = P1

_parse0 = AE.parse


def parse(arm):
    if not arm.startswith("z") and not arm.startswith("dpm"):
        return _parse0(arm)
    if arm.startswith("dpm"):
        return _parse0(arm)
    parts = arm.split("-")
    d = dict(kind="z", eta=float(parts[0][1:]), k=int(parts[1][1:]), init="iid", vm=None, t0=None)
    for p in parts[2:]:
        if p == "lhs":
            d["init"] = "lhs"
        elif p == "q":
            d["init"] = "mid"
        elif p.startswith("vm"):
            d["vm"] = float(p[2:])
        elif p.startswith("t"):
            d["t0"] = int(p[1:])
    return d


_whitened0 = AE.whitened


@torch.no_grad()
def whitened(fam_key, exp, fx, gx, extra, abar, T, space, arm, gen, chunk):
    if arm["kind"] != "z" or arm.get("t0") is None:
        return _whitened0(fam_key, exp, fx, gx, extra, abar, T, space, arm, gen, chunk)
    # truncated start: build the grid on the first t0 + 1 nodes, i.e. t0 ... 0
    t0 = int(arm["t0"])
    assert 1 <= arm["k"] <= t0 + 1 <= T, (arm, T)
    B = fx.shape[0]
    dev = fx.device
    nodes = build_grid(t0 + 1, arm["k"])
    deltas = deltas_of(nodes)
    rec = lambda c, f, g: fam.recon(fam_key, c, f, g)
    step = chunk if (chunk and chunk < B) else B
    outs = []
    for w0 in range(0, B, step):
        w1 = min(w0 + step, B)
        b = w1 - w0
        f, g = fx[w0:w1], gx[w0:w1]
        ex = extra[w0:w1] if extra is not None else None
        fn = fam.eps_fn(fam_key, exp, f, g, ex, AE.S)
        f_t = f.repeat_interleave(AE.S, dim=0)
        g_t = g.repeat_interleave(AE.S, dim=0)
        z = AE.init_noise(f_t.shape, b, gen, arm["init"], dev, f.dtype)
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
                z = math.sqrt(a_nxt) * z0 + math.sqrt(max(1.0 - a_nxt, 0.0)) * eps
        outs.append(rec(torch.sqrt(g_t) * z, f_t, g_t))
    y = torch.cat(outs, dim=0)
    if arm.get("vm"):
        y = AE.varmatch(y, gx, B, AE.S, alpha=arm["vm"])
    return y


AE.parse = parse
AE.whitened = whitened

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--lane", required=True)
    ap.add_argument("--sseeds", default="1001,1002,1003")
    ap.add_argument("--out", default=os.path.join(AE.MY, "results", "align_p1"))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    plan = json.load(open(os.path.abspath(a.plan)))
    sseeds = [int(s) for s in a.sseeds.split(",")]
    for item in plan[a.lane]:
        item = dict(item, arms="p1")
        try:
            AE.evaluate(item, sseeds, out)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[AL2] {item['ds']} {item['variant']} {item['tree']} s{item['seed']}: FAILED {e}", flush=True)
            torch.cuda.empty_cache()
