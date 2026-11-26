"""Family-aware sampler adapters for the whitened Z-space chain.

Three model families appear in the base project.  They do NOT share a
denoiser contract nor a diffusion space:

  diffpts  src/experiments/DiffPTS.py    DiffPTSForecast
           denoiser ConditionalGuidedModel(enc_out, y_t, y_0_hat, gx, t)
           -> history-BLIND: `enc_out` is never read by the denoiser.
           diffusion acts on Y, prior mean = f_phi(X).

  d3u      src/experiments/D3U_nllgx.py  D3UNllGxForecast
           denoiser MLP(y_t, t, enc_out) -> history-AWARE (patch encoder).
           diffusion acts on the RESIDUAL c = y - f_phi(X), prior mean = 0.

  rdit     src/experiments/RDIT.py       RDITForecast
           denoiser ConditionalGuidedModel(enc_out, y_t, y_0_hat, gx, t)
           (the same net as diffpts) but the diffusion acts on the
           RESIDUAL c = (y - f)/gx, prior mean = 0, and the released
           test loop passes y_0_hat = 0 to the denoiser.

In every family the whitened variable

    u = c / sqrt(g_psi)          (diffpts: c = Y - f;  d3u/rdit: c = chain var)

satisfies the EXACT standard VP recursion

    u_t = sqrt(abar_t) u_0 + sqrt(1 - abar_t) eps,     u_0 ~ N(0, I)

so ONE deterministic chain serves all of them; only the tensor handed to the
denoiser and the reconstruction back to the observed scale differ.
"""
from __future__ import annotations
import os, sys, glob, json, re
import torch

MY = os.environ.get("ONEPTS_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = os.environ.get("DIFFPTS_CODE", os.path.join(MY, "third_party", "DiffPTS"))
for _p in (CODE, os.path.join(MY, "fewstep")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BASE = os.environ.get("ONEPTS_CKPT_ROOT", os.path.join(MY, "checkpoints"))
OWN = MY
DATA = os.environ.get("ONEPTS_DATA", os.path.join(MY, "data"))

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity",
            "ExchangeRate", "ILI", "SolarEnergy", "Traffic"]
RATIO = {"Electricity": (0.7, 0.2), "ExchangeRate": (0.7, 0.2),
         "SolarEnergy": (0.7, 0.2), "Traffic": (0.7, 0.2),
         "ILI": (0.7, 0.2)}

VARIANTS = ["DiffPTS_patchtst", "DiffPTS_nsT", "D3U_nllgx", "D3U",
            "NsDiff_nllgx", "RDIT"]
ABLATIONS = ("DiffPTS_nodenoise", "DiffPTS_nofx", "DiffPTS_nogx")

FAMILY = {
    "diffpts": dict(exp_mod="src.experiments.DiffPTS",
                    exp_cls="DiffPTSForecast", space="y",
                    backbone="patchtst", variants=("DiffPTS_patchtst",)),
    "diffpts_nst": dict(exp_mod="src.experiments.DiffPTS",
                        exp_cls="DiffPTSForecast", space="y",
                        backbone="ns_transformer", variants=("DiffPTS_nsT",)),
    "d3u": dict(exp_mod="src.experiments.D3U_nllgx",
                exp_cls="D3UNllGxForecast", space="residual",
                backbone=None, variants=("D3U_nllgx",)),
    "rdit": dict(exp_mod="src.experiments.RDIT",
                 exp_cls="RDITForecast", space="residual",
                 backbone=None, variants=("RDIT",)),
}

_ALL = None


def _all_runs():
    global _ALL
    if _ALL is None:
        out = []
        for root in (f"{BASE}/results", f"{OWN}/runs"):
            for aj in glob.glob(f"{root}/**/args.json", recursive=True):
                d = os.path.dirname(aj)
                if not all(os.path.exists(os.path.join(d, f)) for f in
                           ("model.pth", "cond_pred_model.pth",
                            "cond_pred_model_g.pth")):
                    continue
                try:
                    a = json.load(open(aj))
                except Exception:
                    continue
                out.append((d, a))
        _ALL = out
    return _ALL


def _seed_of(d):
    m = re.findall(r"/seed(\d+)/", d)
    return m[-1] if m else "?"


def _variant_of(d):
    for v in VARIANTS:
        if f"/{v}/" in d:
            return v
    return ""


def resolve(ds, variant=None, family=None, seed="1", allow_quarantine=False):
    """Resolve (ckpt_dir, beta_end, backbone, ratio) for one cell.

    `variant` is a result-group name ("D3U_nllgx", "DiffPTS_patchtst", ...);
    `family` is a key of FAMILY and restricts the search to its variants.
    """
    fams = [family] if family else None
    allowed = set()
    if fams:
        for f in fams:
            allowed.update(FAMILY[f]["variants"])
    best = None
    for d, a in _all_runs():
        if a.get("dataset_type") != ds:
            continue
        if _seed_of(d) != str(seed):
            continue
        v = _variant_of(d)
        if not v:
            continue
        if any(f"/runs/{ab}/" in d for ab in ABLATIONS):
            continue
        if variant and v != variant:
            continue
        if allowed and v not in allowed:
            continue
        if "_quarantine" in d and not allow_quarantine:
            continue
        bb = a.get("cond_backbone")
        score = 0
        if d.startswith(OWN):
            score += 5
        if a.get("beta_end") == 0.02:
            score += 2
        if bb:
            score += 1
        if best is None or score > best[0]:
            best = (score, d, a.get("beta_end"), bb)
    if best is None:
        return None
    _, d, be, bb = best
    return d, be, bb, RATIO.get(ds, (None, None))


# --------------------------------------------------------------------------- #
def build_exp(fam_key, ds, ckpt, beta_end, device="cuda:0", batch_size=32,
              pred_len=None, train_ratio=None, test_ratio=None, save_dir=None):
    import importlib
    spec = FAMILY[fam_key]
    os.chdir(CODE)
    mod = importlib.import_module(spec["exp_mod"])
    cls = getattr(mod, spec["exp_cls"])
    pl = pred_len or (32 if ds == "ILI" else 192)
    save_dir = save_dir or os.path.join(MY, "runs", "fam_tmp")
    os.makedirs(save_dir, exist_ok=True)
    kw = dict(dataset_type=ds, device=device, batch_size=batch_size,
              horizon=1, pred_len=pl, windows=168, lr=1e-3,
              beta_end=beta_end, data_path=DATA, save_dir=save_dir,
              train_ratio=train_ratio, test_ratio=test_ratio)
    if spec["backbone"]:
        kw["cond_backbone"] = spec["backbone"]
    exp = cls(**kw)
    exp._setup_run(1)
    for name in ("model", "cond_pred_model", "cond_pred_model_g"):
        p = os.path.join(ckpt, name + ".pth")
        if os.path.exists(p):
            getattr(exp, name).load_state_dict(
                torch.load(p, map_location=exp.device))
            getattr(exp, name).eval()
    return exp


def endpoints(fam_key, exp, bx, bxm, bym):
    """Return (fx, gx, extra).  fx = f_phi(X), gx = g_psi(X)."""
    lab = exp.label_len
    if fam_key == "rdit":
        fx_full, _ = exp.cond_pred_model(bx, exp.masks, is_training=False)
        fx = fx_full[:, -exp.pred_len:, :]
        gx = exp.cond_pred_model_g(bx)
        return fx, gx, None
    dec_inp = torch.cat(
        [bx[:, -lab:, :],
         torch.zeros([bx.size(0), exp.pred_len, bx.size(2)], device=exp.device)],
        dim=1)
    bym_in = torch.cat([bxm[:, -lab:, :], bym], dim=1)
    out = exp.cond_pred_model(bx, bxm, dec_inp, bym_in)
    if fam_key == "d3u":
        fx, _, enc_out = out
    else:
        fx, _ = out
        enc_out = None
    gx = exp.cond_pred_model_g(bx)
    return fx, gx, enc_out


def eps_fn(fam_key, exp, fx, gx, extra, S):
    """fn(state, fx, gx, t) -> eps.

    `state` is the tensor the network consumes:
      diffpts : Y-space       y_t = f + sqrt(g) u
      d3u     : residual      c_t = sqrt(g) u
      rdit    : residual      c_t = sqrt(g) u
    """
    M = exp.model
    if fam_key == "d3u":
        den = M.diffussion_model
        enc = extra.repeat_interleave(S, dim=0)

        def fn(state, fx_, gx_, t, d=None):
            return den(state, t, enc)
        return fn
    # upstream spells the attribute `diffussion_model` (triple-s typo) in the
    # DiffPTS model class (used by both DiffPTS and RDIT); D3UDiffusion uses the
    # same typo.  Use the tolerant resolver instead of hard-coding either.
    from denoise import denoiser
    den = denoiser(M)
    if fam_key == "rdit":
        def fn(state, fx_, gx_, t, d=None):
            # As in RDIT's released test(), which calls
            #   p_sample_loop(..., torch.zeros_like(fx_tile), gx_tile, ...),
            # the denoiser receives y_0_hat = 0 at inference.
            # The tensor is tiled to the SAMPLE axis.
            zero = torch.zeros_like(state)
            return den(None, state, zero, gx_, t)[0]
        return fn

    def fn(state, fx_, gx_, t, d=None):
        return den(None, state, fx_, gx_, t)[0]
    return fn


def recon(fam_key, chain, fx_t, gx_t):
    """Map the chain variable back to the observed scale Y.

    `chain` is c = sqrt(g) u.  diffpts/d3u: Y = f + c.
    rdit (sigma_mode='nll'): upstream reconstructs Y = c * gx + f.
    """
    if fam_key == "rdit":
        return fx_t + gx_t * chain
    return fx_t + chain


@torch.no_grad()
def official_chain_nu(fam_key, exp, fx, gx, extra, S, bx=None, bxm=None,
                      seed=1234, nu=1.0):
    """Upstream's OWN ancestral chain with the injected noise scaled by `nu`.

    We reuse upstream's p_sample_loop verbatim (pnoise2.p_sample_loop_nu is a
    copy with exactly one changed line), so at nu=1 this is BITWISE identical
    to the published operating point (verified: max|diff| = 0 on all five
    families).  At nu=0 it is the SAME posterior coefficients, the SAME
    network and the SAME schedule, with no noise injected -- i.e. the
    deterministic limit of the identical chain.

    This isolates the injected noise as the single variable.
    """
    from pnoise2 import p_sample_loop_nu
    M = exp.model
    torch.manual_seed(seed)
    if fam_key == "d3u":
        M.set_enc_out(extra)
        y0hat, prior = fx, torch.zeros_like(fx)
    elif fam_key == "rdit":
        y0hat, prior = torch.zeros_like(fx), torch.zeros_like(fx)
    else:
        y0hat, prior = fx, fx
    out = []
    for _ in range(S):
        seq = p_sample_loop_nu(
            M, bx, bxm, y0hat, gx, prior, M.num_timesteps,
            M.alphas, M.one_minus_alphas_bar_sqrt,
            M.alphas_cumprod, M.alphas_cumprod_sum,
            M.alphas_cumprod_prev, M.alphas_cumprod_sum_prev,
            M.betas_tilde, M.betas_bar,
            M.betas_tilde_m_1, M.betas_bar_m_1, nu=nu)
        out.append(seq[-1])
    c = torch.stack(out, dim=1).reshape(fx.shape[0] * S, *fx.shape[1:])
    if fam_key == "d3u":
        return c + fx.repeat_interleave(S, dim=0)
    if fam_key == "rdit":
        return c * gx.repeat_interleave(S, dim=0) + fx.repeat_interleave(S, dim=0)
    return c


@torch.no_grad()
def official_chain(fam_key, exp, fx, gx, extra, S, bx=None, bxm=None,
                   seed=1234):
    """Upstream ancestral chain, faithful per family (prior mean & recon)."""
    import src.layer.diffpts_utils as U
    M = exp.model
    torch.manual_seed(seed)
    out = []
    if fam_key == "d3u":
        M.set_enc_out(extra)
        y0hat, prior = fx, torch.zeros_like(fx)
    elif fam_key == "rdit":
        y0hat, prior = torch.zeros_like(fx), torch.zeros_like(fx)
    else:
        y0hat, prior = fx, fx
    for _ in range(S):
        seq = U.p_sample_loop(
            M, bx, bxm, y0hat, gx, prior, M.num_timesteps,
            M.alphas, M.one_minus_alphas_bar_sqrt, M.alphas_cumprod,
            M.alphas_cumprod_sum, M.alphas_cumprod_prev,
            M.alphas_cumprod_sum_prev, M.betas_tilde, M.betas_bar,
            M.betas_tilde_m_1, M.betas_bar_m_1)
        out.append(seq[-1])
    c = torch.stack(out, dim=1).reshape(fx.shape[0] * S, *fx.shape[1:])
    if fam_key == "d3u":
        return c + fx.repeat_interleave(S, dim=0)
    if fam_key == "rdit":
        return c * gx.repeat_interleave(S, dim=0) + fx.repeat_interleave(S, dim=0)
    return c
