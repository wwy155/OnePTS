"""Second follow-up arm set (fine scan) on top of align_eval.py / align_eval2.py.

Used for the Electricity crps cell (v2/v3 threshold 0.218000, Table 2
'DiffPTS' = ns_transformer family), where the val-selected exact chain is
within 0.0005 of the threshold, and for the newly available checkpoints.

Arm grammar (align_eval2.parse):
  z{eta}-s{k}[-t{t0}][-lhs|-q][-vm{alpha}]   whitened exact kernel
  nu{x}                                      upstream chain, injected noise x nu
  ep / ep-lhs / ep-q                         learned endpoint (degenerate)

The fine set covers
  * eta x k grid with stratified (LHS) and mid-quantile initial noise,
  * truncated starts t0 in {12, 15, 17} -- the inference-time counterpart of
    a smaller beta_end (beta_end itself is a training hyper-parameter and is
    not changed here: no retraining in this task),
  * partial variance matching alpha = 0.25,
  * a finer noise scan of the upstream chain, nu in {0.05, 0.1, 0.8, 0.9}.

Seeding, metrics, snapshots and output format are those of align_eval.py
(imported).  Anchors z0-s5, z0-s10-lhs and ep are recomputed and checked by
align_report.py against the main record.
"""
import os, sys, json, argparse
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import align_eval2 as A2          # patches align_eval.parse / align_eval.whitened
import align_eval as AE

FINE = ["z0-s5", "z0-s10-lhs", "ep",
        "z0.1-s5-lhs", "z0.1-s10-lhs", "z0.1-s20-lhs",
        "z0.25-s10-lhs", "z0.25-s20-lhs", "z0.5-s10-lhs", "z0.5-s20-lhs", "z0.75-s10-lhs",
        "z0.1-s10-q", "z0.25-s10-q", "z0.25-s20-q",
        "z0-s15-lhs", "z0-s15-q",
        "z0-s5-t12-lhs", "z0-s5-t15-lhs", "z0-s5-t17-lhs",
        "z0-s10-t15-lhs", "z0-s10-t17-lhs", "z0-s5-t17-q", "z0-s10-t17-q",
        "z0-s10-lhs-vm0.25", "z0-s20-lhs-vm0.25", "z0-s10-q-vm0.25",
        "nu0.05", "nu0.1", "nu0.8", "nu0.9"]
AE.ARMSETS["fine"] = FINE

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--lane", required=True)
    ap.add_argument("--armset", default="fine")
    ap.add_argument("--sseeds", default="1001,1002,1003")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    plan = json.load(open(os.path.abspath(a.plan)))
    sseeds = [int(s) for s in a.sseeds.split(",")]
    for item in plan[a.lane]:
        item = dict(item, arms=a.armset)
        try:
            AE.evaluate(item, sseeds, out)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[AL3] {item['ds']} {item['variant']} {item['tree']} s{item['seed']}: FAILED {e}", flush=True)
            torch.cuda.empty_cache()
