"""Mean-anchored whitened kernel: new arm family for the MSE side (protocol v2, Doctor task R7-B).

Arm grammar: <base arm>-ma.  The base arm is run unchanged (same code path, same sampling seeds 1001-1003, same
checkpoint snapshot as the aligned evaluation); afterwards every window's S-path cloud is shifted so that its
ensemble mean equals the analytic endpoint mean f_phi(X) of the same replay:
    y_s <- y_s - mean_s(y_s) + f_phi(X)        (per window, per output element; the spread is unchanged)
This is a control-variate / moment-matching step on the whitened residuals (their per-element sample mean is
set to 0).  For the published MSE (squared error of the ensemble mean) the anchored arm gives MSE(f) exactly; the
CRPS changes because the cloud is re-centred.  Anchor arms z0-s5-lhs (no -ma) are recomputed for the merge check.
Records: every checkpoint of every backbone group with 3 valid training seeds already in the aligned evaluation
(results/align, results/v4/align_own, results/d2-fewstep/align_v2); run_dir / tree / seed are copied from those
records and the existing snapshot directory is reused (same sha256).
Output: results/d2-fewstep/align_ma/al_<ds>_<variant>_<tree>_s<seed>.json (merged by tag into the v2 tables).
Usage: python3 v2_anchor_eval.py DATASET [DATASET ...]
"""
import glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fam_ns  # noqa: F401  (NsDiff family)
import align_eval as AE
import align_eval2  # noqa: F401  (-q / -t grammar; patches AE.parse / AE.whitened)
import torch

AE.FAMKEY["NsDiff_nllgx"] = "nsdiff"
MY = AE.MY
OUT = os.path.join(MY, "results", "d2-fewstep", "align_ma")
BASE_ARMS = ["z0-s1-lhs", "z0-s3-lhs", "z0-s5-lhs", "z0-s20-lhs", "nu0"]
_parse0, _run0 = AE.parse, AE.run_arm


def parse(arm):
    if arm.endswith("-ma"):
        d = dict(_parse0(arm[:-3]))
        d["ma"] = True
        return d
    return _parse0(arm)


@torch.no_grad()
def run_arm(arm, fam_key, exp, fx, gx, extra, bx, bxm, abar, T, space, seed, gen, chunk):
    y = _run0(arm, fam_key, exp, fx, gx, extra, bx, bxm, abar, T, space, seed, gen, chunk)
    if not arm.get("ma"):
        return y
    B, S = fx.shape[0], AE.S
    v = y.view(B, S, *fx.shape[1:])
    v = v - v.mean(dim=1, keepdim=True) + fx.unsqueeze(1)
    return v.reshape(B * S, *fx.shape[1:])


AE.parse, AE.run_arm = parse, run_arm


def items_for(ds):
    seen, out = set(), []
    for d in ("align", "v4/align_own", "d2-fewstep/align_v2"):
        for fp in sorted(glob.glob(f"{MY}/results/{d}/al_{ds}_*_s*.json")):
            tag = os.path.basename(fp)[3:-5]
            if tag in seen:
                continue
            j = json.load(open(fp))
            if str(j.get("valid_note", "")).startswith("INVALID"):
                continue
            seen.add(tag)
            out.append(dict(ds=ds, variant=j["variant"], tree=j["tree"], seed=str(j["ck_seed"]), run_dir=j["run_dir"],
                            note="mean-anchored arms (R7)"))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    for ds in sys.argv[1:]:
        for it in items_for(ds):
            nu_ok = AE.FAMKEY[it["variant"]] != "nsdiff"
            name = f"ma_{'nu' if nu_ok else 'nonu'}"
            AE.ARMSETS[name] = ["z0-s5-lhs"] + [a + "-ma" for a in BASE_ARMS if nu_ok or not a.startswith("nu")]
            it["arms"] = name
            try:
                AE.evaluate(it, [1001, 1002, 1003], OUT)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"[MA] {ds} {it['variant']} {it['tree']} s{it['seed']}: FAILED {e}", flush=True)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
