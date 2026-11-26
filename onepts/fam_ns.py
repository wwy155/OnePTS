"""NsDiff (NsDiff_nllgx variant) as a fifth forecaster family for the whitened sampler.

Importing this module registers the family `nsdiff` in fam.py (monkeypatch; fam.py itself is unchanged).

Why the whitened kernel is exact for this variant
  NsDiff_nllgx trains with y_sigma := g_psi(X) (src/experiments/NsDiff_nllgx.py, _process_train_batch), so
  the forward noise variance cal_forward_noise = (betas_bar - betas_tilde) g + betas_tilde y_sigma = betas_bar g,
  and models/NsDiff.py sets betas_bar = 1 - alphas_cumprod.  The training marginal is therefore
      y_t = sqrt(abar_t) y_0 + (1 - sqrt(abar_t)) f + sqrt((1 - abar_t) g) e,      e ~ N(0, I),
  i.e. in z = (y - f) / sqrt(g):  z_t = sqrt(abar_t) z_0 + sqrt(1 - abar_t) e, the standard DDPM marginal, and
  the network output is the eps of that marginal (loss ||e - eps_theta||^2).  The released sampler of this
  variant (layer/nsdiff_utils.p_sample) instead re-estimates Sigma_Y0 from sigma_theta at every step and injects
  noise of variance sigma_theta, which does not match the training marginal.

Network interface: model(x, x_mark, y_t, f, g, t) -> (eps, sigma); the context window x and its time features
x_mark are needed by the denoiser, so `extra` carries cat([x, x_mark], -1) (sliceable along the window axis).
Released ancestral sampler: nsdiff_utils.p_sample_loop with the S paths tiled along the batch axis (as in the
released test loop), T = 100 steps.
"""
import torch
import fam

EPS = 10e-8          # as in src/experiments/NsDiff_nllgx.py
fam.FAMILY["nsdiff"] = dict(exp_mod="src.experiments.NsDiff_nllgx", exp_cls="NsDiffNllGxForecast",
                            space="y", backbone=None, variants=("NsDiff_nllgx",))
_endpoints0, _eps_fn0, _official0 = fam.endpoints, fam.eps_fn, fam.official_chain


def endpoints(fam_key, exp, bx, bxm, bym):
    if fam_key != "nsdiff":
        return _endpoints0(fam_key, exp, bx, bxm, bym)
    lab = exp.label_len
    dec_inp = torch.cat([bx[:, -lab:, :], torch.zeros([bx.size(0), exp.pred_len, bx.size(2)], device=exp.device)],
                        dim=1)
    bym_in = torch.cat([bxm[:, -lab:, :], bym], dim=1)
    fx, _ = exp.cond_pred_model(bx, bxm, dec_inp, bym_in)
    gx = exp.cond_pred_model_g(bx) + EPS
    return fx, gx, torch.cat([bx, bxm], dim=-1)


def eps_fn(fam_key, exp, fx, gx, extra, S):
    if fam_key != "nsdiff":
        return _eps_fn0(fam_key, exp, fx, gx, extra, S)
    M = exp.model
    N = fx.shape[-1]
    x = extra[..., :N].repeat_interleave(S, dim=0)
    xm = extra[..., N:].repeat_interleave(S, dim=0)

    def fn(state, fx_, gx_, t, d=None):
        return M(x, xm, state, fx_, gx_, t)[0]
    return fn


@torch.no_grad()
def official_chain(fam_key, exp, fx, gx, extra, S, bx=None, bxm=None, seed=1234):
    if fam_key != "nsdiff":
        return _official0(fam_key, exp, fx, gx, extra, S, bx=bx, bxm=bxm, seed=seed)
    import src.layer.nsdiff_utils as U
    M = exp.model
    torch.manual_seed(seed)
    N = fx.shape[-1]
    B = fx.shape[0]
    step = max(1, 3200 // S)                       # windows per call (memory bound)
    outs = []
    for w0 in range(0, B, step):
        w1 = min(w0 + step, B)
        f_t = fx[w0:w1].repeat_interleave(S, dim=0)
        g_t = gx[w0:w1].repeat_interleave(S, dim=0)
        x_t = extra[w0:w1, :, :N].repeat_interleave(S, dim=0)
        xm_t = extra[w0:w1, :, N:].repeat_interleave(S, dim=0)
        seq = U.p_sample_loop(M, x_t, xm_t, f_t, g_t, f_t, M.num_timesteps, M.alphas,
                              M.one_minus_alphas_bar_sqrt, M.alphas_cumprod, M.alphas_cumprod_sum,
                              M.alphas_cumprod_prev, M.alphas_cumprod_sum_prev, M.betas_tilde, M.betas_bar,
                              M.betas_tilde_m_1, M.betas_bar_m_1)
        outs.append(seq[-1])
    return torch.cat(outs, dim=0)


fam.endpoints, fam.eps_fn, fam.official_chain = endpoints, eps_fn, official_chain
