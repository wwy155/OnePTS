"""Second-order multistep solver (DPM-Solver++ 2M) on the whitened variable.

The whitened variable z = (c - prior)/sqrt(g) follows an exact VP diffusion,
so the data-prediction form of DPM-Solver++ applies verbatim with
alpha_t = sqrt(abar_t), sigma_t = sqrt(1 - abar_t), lambda_t = log(alpha_t/sigma_t).
The first step (and the 1-node case) reduces to the DDIM map used by z_chain.
"""
from __future__ import annotations
import math
import torch


@torch.no_grad()
def z_dpmpp2m(eps_fn, fx, gx, abar, nodes, S=100, gen=None, space="y", recon=None,
              chunk=None):
    B = fx.shape[0]
    if chunk is not None and chunk < B:
        outs = []
        for w0 in range(0, B, chunk):
            w1 = min(w0 + chunk, B)
            outs.append(z_dpmpp2m(eps_fn, fx[w0:w1], gx[w0:w1], abar, nodes, S=S,
                                  gen=gen, space=space, recon=recon, chunk=None))
        return torch.cat(outs, dim=0)
    device = fx.device
    fx_t = fx.repeat_interleave(S, dim=0)
    gx_t = gx.repeat_interleave(S, dim=0)
    sg = torch.sqrt(gx_t)
    z = torch.randn(fx_t.shape, device=device, dtype=fx.dtype, generator=gen)
    al = [math.sqrt(float(abar[n])) for n in nodes]
    si = [math.sqrt(max(1.0 - float(abar[n]), 1e-12)) for n in nodes]
    lam = [math.log(a / s) for a, s in zip(al, si)]
    x0_prev, h_prev = None, None
    x0 = None
    for k, n_cur in enumerate(nodes):
        y_t = sg * z if space == "residual" else fx_t + sg * z
        tt = torch.tensor([n_cur], device=device, dtype=torch.long)
        eps = eps_fn(y_t, fx_t, gx_t, tt, None)
        x0 = (z - si[k] * eps) / al[k]
        if k == len(nodes) - 1:
            break
        h = lam[k + 1] - lam[k]
        if x0_prev is None:
            D = x0
        else:
            r = h_prev / h
            D = (1.0 + 1.0 / (2.0 * r)) * x0 - (1.0 / (2.0 * r)) * x0_prev
        z = (si[k + 1] / si[k]) * z - al[k + 1] * (math.exp(-h) - 1.0) * D
        x0_prev, h_prev = x0, h
    chain = sg * x0
    if recon is not None:
        return recon(chain, fx_t, gx_t)
    return (torch.zeros_like(fx_t) if space == "residual" else fx_t) + chain
