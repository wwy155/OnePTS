"""Exact Z-space transcription of the upstream ancestral chain, with a knob
for the injected noise.

Derivation
----------
Upstream (src/layer/diffpts_utils.py::p_sample), in Y space, with prior
mean `f` (the endpoint mean) and per-element variance g = g_psi(X):

    y0hat = [ y_t - (1-sqrt(abar_t)) f - sqrt(betas_tilde_t * g) eps ] / sqrt(abar_t)
    mu    = g0 * y0hat + g1 * y_t + g2 * f
    y_t-1 = mu + sqrt(betas_tilde_t * g) z

Write the state as  y_t = prior + sqrt(g) * Z  where `prior` is the chain's
prior mean (f for the DiffPTS family, 0 for the residual families), and
Z = (y_t - prior)/sqrt(g).  Then

    y0hat  = prior + sqrt(g) * Z0hat,   Z0hat = (Z - sqrt(betas_tilde_t) eps)/sqrt(abar_t)
    mu     = (g0+g1+g2) * prior + sqrt(g) * (g0 Z0hat + g1 Z)

so the whitened update is

    Z' = g0 Z0hat + g1 Z + (g0+g1+g2-1) * prior/sqrt(g) + sqrt(betas_tilde_t) z

The offset term is ZERO for the residual families (prior = 0) but NOT for the
Y-space family: upstream's gamma coefficients do not sum to one (measured
0.991 at t=19), so upstream's chain contracts the mean toward zero instead
of preserving the prior mean.  We reproduce it faithfully -- this module is a
transcription, not a correction.

`nu` scales ONLY the injected noise:
    nu = 1  -> identical to the upstream chain (validation row)
    nu = 0  -> the same posterior coefficients with no noise injected, i.e.
               the deterministic limit of the identical chain.  This isolates
               the injected noise as the single variable.
"""
from __future__ import annotations
import math
import torch

from src.layer.diffpts_utils import extract, calc_gammas


def _prior_of(fx, space):
    return torch.zeros_like(fx) if space == "residual" else fx


def _state(prior_t, gx_t, z, space):
    if space == "residual":
        return torch.sqrt(gx_t) * z
    return prior_t + torch.sqrt(gx_t) * z


@torch.no_grad()
def z_ancestral_nu(eps_fn, fx, gx, model, S=100, gen=None, nu=1.0, space="y",
                  recon=None):
    """Whitened ancestral chain with a noise-scale knob.

    eps_fn(y_t, fx, gx, t_idx) -> eps      (y_t is the tensor the net consumes)
    returns (B*S, O, N) samples on the observed scale.
    """
    device = fx.device
    M = model
    fx_t = fx.repeat_interleave(S, dim=0)
    gx_t = gx.repeat_interleave(S, dim=0)
    prior_t = _prior_of(fx_t, space)
    z = torch.randn(fx_t.shape, device=device, dtype=fx.dtype, generator=gen)
    om_sq = M.one_minus_alphas_bar_sqrt
    T = M.num_timesteps
    for t in reversed(range(1, T)):          # upstream: 19,18,...,1
        tt = torch.tensor([t], device=device, dtype=torch.long)
        y_t = _state(prior_t, gx_t, z, space)
        eps = eps_fn(y_t, fx_t, gx_t, tt).to(device).detach()
        z_rand = torch.randn(y_t.shape, device=device, dtype=y_t.dtype,
                              generator=gen)
        sqrt_alpha_bar_t = (1.0 - extract(om_sq, tt, y_t).square()).sqrt()
        betas_tilde = extract(M.betas_tilde, tt, y_t)
        # EXACT upstream call (src/layer/diffpts_utils.py:195), 10 positional args
        g0, g1, g2 = calc_gammas(
            M.alphas, M.alphas_cumprod, M.alphas_cumprod_sum,
            M.alphas_cumprod_prev, M.alphas_cumprod_sum_prev,
            M.betas_tilde_m_1, M.betas_bar_m_1, gx_t, gx_t, tt)
        z0hat = (z - torch.sqrt(betas_tilde) * eps) / sqrt_alpha_bar_t
        off = (g0 + g1 + g2 - 1.0) * prior_t / torch.sqrt(gx_t)
        z = g0 * z0hat + g1 * z + off + nu * torch.sqrt(betas_tilde) * z_rand
    # final step (upstream p_sample_t_1to0 at index 0: no noise injected)
    tt = torch.tensor([0], device=device, dtype=torch.long)
    y_t = _state(prior_t, gx_t, z, space)
    eps = eps_fn(y_t, fx_t, gx_t, tt).to(device).detach()
    sqrt_alpha_bar_t = (1.0 - extract(om_sq, tt, y_t).square()).sqrt()
    betas_bar = extract(M.betas_bar, tt, y_t)
    z = (z - torch.sqrt(betas_bar) * eps) / sqrt_alpha_bar_t
    chain = torch.sqrt(gx_t) * z
    if recon is not None:
        return recon(chain, fx_t, gx_t)
    return prior_t + chain


@torch.no_grad()
def z_ancestral(eps_fn, fx, gx, model, S=100, gen=None):
    """nu = 1 transcription of the upstream chain (kept for API symmetry)."""
    return z_ancestral_nu(eps_fn, fx, gx, model, S=S, gen=gen, nu=1.0)


@torch.no_grad()
def pure_endpoint(fx, gx, S=100, gen=None):
    """No denoiser at all: sample the learned endpoint N(f_phi(X), g_psi(X)).

    This is the "w/o denoise" reference: how much of the accuracy comes from
    the endpoint alone?  It costs ZERO denoiser calls.
    """
    device = fx.device
    fx_t = fx.repeat_interleave(S, dim=0)
    gx_t = gx.repeat_interleave(S, dim=0)
    z = torch.randn(fx_t.shape, device=device, dtype=fx.dtype, generator=gen)
    return fx_t + torch.sqrt(gx_t) * z


@torch.no_grad()
def z_ancestral_prefixes(eps_fn, fx, gx, model, S=100, gen=None, space="y"):
    """Same chain, but returns the cloud AFTER every upstream node."""
    device = fx.device
    M = model
    fx_t = fx.repeat_interleave(S, dim=0)
    gx_t = gx.repeat_interleave(S, dim=0)
    prior_t = _prior_of(fx_t, space)
    z = torch.randn(fx_t.shape, device=device, dtype=fx.dtype, generator=gen)
    pref = []
    om_sq = M.one_minus_alphas_bar_sqrt
    T = M.num_timesteps
    for t in reversed(range(1, T)):
        tt = torch.tensor([t], device=device, dtype=torch.long)
        y_t = _state(prior_t, gx_t, z, space)
        eps = eps_fn(y_t, fx_t, gx_t, tt).to(device).detach()
        z_rand = torch.randn(y_t.shape, device=device, dtype=y_t.dtype,
                              generator=gen)
        sqrt_alpha_bar_t = (1.0 - extract(om_sq, tt, y_t).square()).sqrt()
        betas_tilde = extract(M.betas_tilde, tt, y_t)
        g0, g1, g2 = calc_gammas(
            M.alphas, M.alphas_cumprod, M.alphas_cumprod_sum,
            M.alphas_cumprod_prev, M.alphas_cumprod_sum_prev,
            M.betas_tilde_m_1, M.betas_bar_m_1, gx_t, gx_t, tt)
        z0hat = (z - torch.sqrt(betas_tilde) * eps) / sqrt_alpha_bar_t
        off = (g0 + g1 + g2 - 1.0) * prior_t / torch.sqrt(gx_t)
        z = g0 * z0hat + g1 * z + off + torch.sqrt(betas_tilde) * z_rand
        pref.append(prior_t + torch.sqrt(gx_t) * z)
    tt = torch.tensor([0], device=device, dtype=torch.long)
    y_t = _state(prior_t, gx_t, z, space)
    eps = eps_fn(y_t, fx_t, gx_t, tt).to(device).detach()
    sqrt_alpha_bar_t = (1.0 - extract(om_sq, tt, y_t).square()).sqrt()
    betas_bar = extract(M.betas_bar, tt, y_t)
    z = (z - torch.sqrt(betas_bar) * eps) / sqrt_alpha_bar_t
    pref.append(prior_t + torch.sqrt(gx_t) * z)
    return pref
