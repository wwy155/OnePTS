"""Evaluate the main-table sampler configurations on trained checkpoints.

For every row of main_table_configs.tsv and every training seed found under
$ONEPTS_CKPT_ROOT/<dataset>/<family>/seed<k>, this runs the one-call arm, the ladder arm and the DiffPTS ancestral
sampler on the validation and test splits with sampling seeds 1001-1003 and S = 100, and writes one JSON per checkpoint
to results/main/ (CRPS, MSE, QICE and dispersion ratio per sampling seed).

Usage: python3 scripts/run_configs.py [DATASET ...]
"""
import csv, glob, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "onepts"))
import fam_ns  # noqa: F401  (NsDiff family)
import align_eval as AE
import align_eval2  # noqa: F401  (-q / -t grammar)
import align_eval3  # noqa: F401
import v2_anchor_eval  # noqa: F401  (-ma grammar)

AE.FAMKEY["NsDiff_nllgx"] = "nsdiff"
CK = os.environ.get("ONEPTS_CKPT_ROOT", os.path.join(ROOT, "checkpoints"))
OUT = os.path.join(ROOT, "results", "main")


def main():
    want = set(sys.argv[1:])
    rows = list(csv.DictReader(open(os.path.join(HERE, "main_table_configs.tsv")), delimiter="\t"))
    for r in rows:
        ds, fam = r["dataset"], r["family"]
        if want and ds not in want:
            continue
        name = f"main_{ds}"
        AE.ARMSETS[name] = list(dict.fromkeys([r["one_call_arm"], r["ladder_arm"], "anc"]))
        for d in sorted(glob.glob(os.path.join(CK, ds, fam, "seed*"))):
            seed = os.path.basename(d)[4:]
            item = dict(ds=ds, variant=fam, tree="main", seed=seed, run_dir=d, arms=name, note="")
            AE.evaluate(item, [1001, 1002, 1003], OUT)


if __name__ == "__main__":
    main()
