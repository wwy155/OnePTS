"""Evaluation harness for FewStep-PTS (own copy of the DiffPTS code tree).

Mirrors the official evaluation protocol exactly:
  * same dataset / scaler / non-overlapping block loader (MultivariateFast)
  * metrics on the SCALED data (invtrans_loss is False in the official config)
  * CRPS / MSE / MAE / RMSE element-wise over (B*O*N) rows, CRPS over S=100
  * QICE with n_bins=10, accumulated globally over the whole test set

Adds:
  * the Z-space few-step chain (zspace.z_chain)
  * a fast, bit-equivalent CRPS (metrics_fast)
"""
from __future__ import annotations
import os
import sys
import json
import time

import numpy as np
import torch

MY = os.environ.get("ONEPTS_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.environ.get("DIFFPTS_CODE", os.path.join(MY, "third_party", "DiffPTS"))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
if os.path.join(MY, "fewstep") not in sys.path:
    sys.path.insert(0, os.path.join(MY, "fewstep"))

import metrics_fast as MF
from denoise import denoiser


# --------------------------------------------------------------------------- #
#  Atomic extraction patch (shared-dataset race fix)
#
#  torch_timeseries.dataset.utils.extract_archive writes single-file .gz
#  archives with  open(target, "wb")  -- i.e. it TRUNCATES the shared file in
#  place.  The dataset loader re-extracts on EVERY run, so two jobs that touch
#  the same dataset (e.g. Solar) race: one reads the file while the other is
#  halfway through rewriting it, yielding "No columns to parse from file".
#
#  We patch the .gz branch to write to a temp file and os.replace() it into
#  position (atomic on POSIX), so a reader always sees either the old complete
#  file or the new complete file.  The shared dataset itself is never modified.
# --------------------------------------------------------------------------- #
def _patch_atomic_extract():
    try:
        import gzip, shutil, os as _os
        import torch_timeseries.dataset.utils as _du
    except Exception:
        return False
    if getattr(_du, "_atomic_extract_patched", False):
        return True
    _orig = _du.extract_archive

    def extract_archive(from_path, to_path=None, remove_finished=False):
        if to_path is None:
            to_path = _os.path.dirname(from_path)
        lower = from_path.lower()
        if lower.endswith(".gz"):
            target = _os.path.join(to_path, _os.path.basename(from_path)[:-len(".gz")])
            tmp = target + ".tmp_extract_%d" % _os.getpid()
            with gzip.open(from_path, "rb") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
            _os.replace(tmp, target)          # atomic
            if remove_finished:
                _os.remove(from_path)
            return to_path
        return _orig(from_path, to_path, remove_finished)

    _du.extract_archive = extract_archive
    _du._atomic_extract_patched = True
    return True


_patch_atomic_extract()

from zspace import build_grid, deltas_of, z_chain

DATA = os.environ.get("ONEPTS_DATA", os.path.join(MY, "data"))


# --------------------------------------------------------------------------- #
class QICEAccum:
    """Global QICE accumulator, identical semantics to src/metrics/QICE.py."""

    def __init__(self, n_bins=10):
        self.n_bins = n_bins
        self.counts = np.zeros(n_bins, dtype=np.float64)
        self.total = 0

    def update(self, preds, targets):
        p = preds.reshape(-1, preds.shape[-1])
        t = targets.reshape(-1)
        q = np.arange(self.n_bins + 1) * (100.0 / self.n_bins)
        yq = np.percentile(p, q, axis=1)
        mem = ((t[None, :] - yq) > 0).astype(int)
        b = mem.sum(axis=0)
        cnt = np.array([(b == v).sum() for v in range(self.n_bins + 2)],
                       dtype=np.float64)
        cnt[1] += cnt[0]
        cnt[-2] += cnt[-1]
        cnt = cnt[1:-1]
        self.counts += cnt
        self.total += cnt.sum()

    def compute(self):
        ratio = self.counts / self.total
        return float(np.abs(np.ones(self.n_bins) / self.n_bins - ratio).mean())


# --------------------------------------------------------------------------- #
def build_exp(dataset, ckpt_dir, beta_end, device="cuda:0", batch_size=32,
              pred_len=None, data_path=DATA, save_dir=None,
              train_ratio=None, test_ratio=None):
    os.chdir(CODE)          # the official code loads ./configs/nsdiff.yml
    from src.experiments.DiffPTS import DiffPTSForecast
    pl = pred_len or (32 if dataset == "ILI" else 192)
    save_dir = save_dir or os.path.join(MY, "runs", "eval_tmp")
    os.makedirs(save_dir, exist_ok=True)
    exp = DiffPTSForecast(
        dataset_type=dataset, device=device, batch_size=batch_size,
        horizon=1, pred_len=pl, windows=168, cond_backbone="patchtst",
        lr=1e-3, beta_end=beta_end, data_path=data_path, save_dir=save_dir,
        train_ratio=train_ratio, test_ratio=test_ratio)
    exp._setup_run(1)
    exp.model.load_state_dict(torch.load(os.path.join(ckpt_dir, "model.pth"),
                                         map_location=exp.device))
    exp.cond_pred_model.load_state_dict(
        torch.load(os.path.join(ckpt_dir, "cond_pred_model.pth"),
                   map_location=exp.device))
    exp.cond_pred_model_g.load_state_dict(
        torch.load(os.path.join(ckpt_dir, "cond_pred_model_g.pth"),
                   map_location=exp.device))
    exp.model.eval()
    exp.cond_pred_model.eval()
    exp.cond_pred_model_g.eval()
    exp.teacher_ckpt_dir = ckpt_dir
    return exp


def endpoints(exp, batch_x, batch_x_mark, batch_y_mark):
    """f_phi(X) and g_psi(X) exactly as in the official _process_val_batch."""
    lab = exp.label_len
    dec_inp_pred = torch.zeros([batch_x.size(0), exp.pred_len,
                                batch_x.size(2)], device=exp.device)
    dec_inp_label = batch_x[:, -lab:, :]
    dec_inp = torch.cat([dec_inp_label, dec_inp_pred], dim=1)
    batch_y_mark_input = torch.cat([batch_x_mark[:, -lab:, :], batch_y_mark],
                                   dim=1)
    fx, _ = exp.cond_pred_model(batch_x, batch_x_mark, dec_inp,
                                 batch_y_mark_input)
    gx = exp.cond_pred_model_g(batch_x)
    return fx, gx


def make_eps_fn(exp, student=None):
    if student is None:
        den = denoiser(exp.model)

        def fn(y_t, fx, gx, t, d):
            return den(None, y_t, fx, gx, t)[0]
    else:
        def fn(y_t, fx, gx, t, d):
            return student(None, y_t, fx, gx, t, delta=d)[0]
    return fn


# --------------------------------------------------------------------------- #
@torch.no_grad()
def z_chain_eps(eps_fn, fx, gx, abar, nodes, S=100, eta=0.0, gen=None):
    """Thin wrapper around zspace.z_chain used by the latency benchmark."""
    from zspace import z_chain as _zc
    return _zc(eps_fn, fx, gx, abar, nodes, S=S, eta=eta, gen=gen)


def evaluate(exp, ts, S=100, eta=0.0, final_noise=0.0, student=None,
             limit_windows=None, chunk=None, seed=1234, use_official=False,
             collect_gstats=False):
    """Evaluate one sampler configuration over the test set."""
    eps_fn = make_eps_fn(exp, student)
    abar = exp.model.alphas_cumprod.to(exp.device).float()
    T = abar.shape[0]
    if ts is not None:
        ts = list(ts)
    crps_sum, crps_n = 0.0, 0
    se = 0.0
    ae = 0.0
    se2 = 0.0
    n_el = 0
    qice = QICEAccum()
    gvals = []
    torch.manual_seed(seed)
    np.random.seed(seed)
    seen = 0
    t0 = time.time()
    gen = torch.Generator(device=exp.device)
    gen.manual_seed(seed)
    for batch_x, batch_y, _ox, _oy, batch_x_mark, batch_y_mark in exp.test_loader:
        batch_x = batch_x.to(exp.device).float()
        batch_y = batch_y.to(exp.device).float()
        batch_x_mark = batch_x_mark.to(exp.device).float()
        batch_y_mark = batch_y_mark.to(exp.device).float()
        fx, gx = endpoints(exp, batch_x, batch_x_mark, batch_y_mark)
        if collect_gstats:
            gvals.append(gx.detach().float().cpu().numpy())
        B = batch_x.size(0)
        if use_official:
            y = official_chain(exp, fx, gx, S)
            preds = y.view(B, S, exp.pred_len, batch_x.size(2))
        else:
            y = z_chain(eps_fn, fx, gx, abar, ts, S=S, eta=eta,
                        final_noise=final_noise, chunk=chunk, gen=gen)
            preds = y.view(B, S, exp.pred_len, batch_x.size(2))
        truths = batch_y[:, -exp.pred_len:, :]
        # official layout: (B,O,N,S) -- the sample axis must be LAST
        p = preds.detach().cpu().numpy().astype(np.float64)
        p = np.transpose(p, (0, 2, 3, 1))
        t = truths.detach().cpu().numpy().astype(np.float64)
        rows = p.reshape(-1, p.shape[-1])
        trow = t.reshape(-1)
        c = MF.crps_empirical(rows, trow)
        crps_sum += float(c.sum())
        crps_n += c.size
        pm = p.mean(axis=-1)
        d = pm - t
        se += float((d ** 2).sum())
        ae += float(np.abs(d).sum())
        se2 += float((d ** 2).sum())
        n_el += d.size
        qice.update(p, t)
        seen += B
        if limit_windows is not None and seen >= limit_windows:
            break
    out = {
        "crps": crps_sum / max(crps_n, 1),
        "mse": se / max(n_el, 1),
        "mae": ae / max(n_el, 1),
        "rmse": float(np.sqrt(se / max(n_el, 1))),
        "qice": qice.compute(),
        "n_windows": seen,
        "n_rows": crps_n,
        "seconds": time.time() - t0,
        "steps": (len(ts) if ts is not None else 20),
        "nodes": list(ts) if ts is not None else None,
    }
    if collect_gstats and gvals:
        g = np.concatenate([x.reshape(-1) for x in gvals])
        out["g_min"] = float(g.min())
        out["g_median"] = float(np.median(g))
        out["g_max"] = float(g.max())
    return out


@torch.no_grad()
def official_chain(exp, fx, gx, S, x=None, x_mark=None):
    """The official ancestral sampler (src/layer/diffpts_utils.p_sample_loop).

    Used as the reference row: it is the sampler that produced the published
    DiffPTS numbers.  The 100 sample chains are executed serially, exactly as
    upstream does (upstream's minisample=1, n_z_samples=100).

    `x` / `x_mark` are the real history tensors; upstream passes them to the
    model, which recomputes the context encoding at EVERY reverse step even
    though the denoiser discards it.  Passing the real history keeps the
    wall-clock comparison honest.  (DiffPTS.forward ignores the encoded
    context -- ConditionalGuidedModel.forward never reads its `x` argument --
    so the numerical result is identical either way.)
    """
    import src.layer.diffpts_utils as U
    M = exp.model
    B = fx.shape[0]
    y_T_mean = fx
    out = []
    for _ in range(S):
        seq = U.p_sample_loop(
            M, x, x_mark, fx, gx, y_T_mean, M.num_timesteps,
            M.alphas, M.one_minus_alphas_bar_sqrt, M.alphas_cumprod,
            M.alphas_cumprod_sum, M.alphas_cumprod_prev,
            M.alphas_cumprod_sum_prev, M.betas_tilde, M.betas_bar,
            M.betas_tilde_m_1, M.betas_bar_m_1)
        out.append(seq[-1])
    return torch.stack(out, dim=1).reshape(B * S, *fx.shape[1:])
