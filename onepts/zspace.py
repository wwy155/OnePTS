"""Z-space few-step sampler + Delta-conditioned student (FewStep-PTS core).

Whitening (artifacts/idea-d2-fewstep.md, Theorem 1)
----------------------------------------------------
    Z := (Y - f_phi(X)) / sqrt(g_psi(X))          (g is a VARIANCE in the code)

With  Z_t = sqrt(abar_t) Z_0 + sqrt(1-abar_t) eps   the whitened forward process
is *exactly* the standard VP diffusion, so standard few-step machinery applies.
The inverse map is  Y = f_phi(X) + sqrt(g_psi(X)) * Z.

Verified algebra (matches src/layer/diffpts_utils.py::q_sample):
    Y_t = sqrt(abar_t) Y_0 + (1-sqrt(abar_t)) f + sqrt(1-abar_t) sqrt(g) eps
    =>  Z_t = (Y_t - f)/sqrt(g) = sqrt(abar_t) Z_0 + sqrt(1-abar_t) eps

Node structure mirrors the official sampler exactly
----------------------------------------------------
The official chain (src/layer/diffpts_utils.py::p_sample_loop) visits source
indices 19,18,...,1 (one denoiser call each) and then performs ONE more call at
index 0 that maps the (essentially clean) index-0 state to the final sample.
So the teacher spends T=20 denoiser calls on the node list [19,18,...,0].

Our chain uses the SAME node structure, so "NFE" is directly comparable:

    nodes  n_1=19 > n_2 > ... > n_s = 0        (s nodes, s denoiser calls)
    for k = 1..s-1 :  eps = eps_theta(z_{n_k});  z0_hat = (z - sqrt(1-a_k) eps)/sqrt(a_k)
                       z_next = sqrt(a_{k+1}) z0_hat + sqrt(1-a_{k+1}) eps     (DDIM, eta=0)
    for k = s     :  eps = eps_theta(z_{n_s});  z_final = z0_hat              (clean estimate)

`s` = number of denoiser calls = "steps" in the paper tables.
For s=20 the node list is exactly [19,...,0], i.e. the teacher's own grid.

The delta (step size) seen by the Delta-conditioned student is the JUMP SIZE:
    delta_k = n_k - n_{k+1}  (internal jumps)
    delta_s = n_s - 0        (last call, jumps straight to the clean end)
so for s=20 all deltas are 1 except the last (0) -> the student hot-starts as
the teacher; for s=1 the single delta is 19 -> a genuinely different regime.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
#  time grid
# --------------------------------------------------------------------------- #
def build_grid(T: int = 20, s: int = 1):
    """Descending node list of length `s`, from T-1 down to 0.

    s == 1 -> [T-1]  (one call, straight to the clean estimate)
    s >= 2 -> nodes ending at 0, gaps distributed as evenly as possible.
    """
    assert 1 <= s <= T, (s, T)
    if s == 1:
        return [T - 1]
    n_gaps = s - 1
    assert n_gaps <= T - 1, (s, T)
    base, rem = divmod(T - 1, n_gaps)
    gaps = [base + 1] * rem + [base] * (n_gaps - rem)
    nodes = [T - 1]
    for g in gaps:
        nodes.append(nodes[-1] - g)
    assert nodes[-1] == 0, nodes
    assert all(nodes[k] > nodes[k + 1] for k in range(len(nodes) - 1)), nodes
    return nodes


def deltas_of(nodes):
    """Jump size seen by each node (last one jumps straight to the clean end)."""
    out = []
    for k in range(len(nodes) - 1):
        out.append(nodes[k] - nodes[k + 1])
    out.append(nodes[-1])          # last node -> clean
    return out


# --------------------------------------------------------------------------- #
#  the Z-space chain
# --------------------------------------------------------------------------- #
@torch.no_grad()
@torch.no_grad()
def z_chain(eps_fn, fx, gx, abar, nodes, S=100, eta=0.0, final_noise=0.0,
            chunk=None, gen=None, space="y", recon=None):
    """Run the few-step chain in Z space.

    eps_fn(y_t, fx, gx, t_idx, delta_idx) -> eps
              y_t : (M, O, N)   current state in Y space
              fx  : (M, O, N)   endpoint mean f_phi(X)
              gx  : (M, O, N)   endpoint VARIANCE g_psi(X)
              t_idx / delta_idx : (1,) long tensors
    returns y : (B*S, O, N) final samples in Y space, ordered b*S+s so that
               view(B, S, O, N) recovers the per-window cloud.

    `chunk` splits along the WINDOW axis only (never the sample axis), so the
    per-window cloud grouping is preserved exactly.
    """
    device = fx.device
    B = fx.shape[0]
    deltas = deltas_of(nodes)
    if chunk is not None and chunk < B:
        outs = []
        for w0 in range(0, B, chunk):
            w1 = min(w0 + chunk, B)
            outs.append(z_chain(eps_fn, fx[w0:w1], gx[w0:w1], abar, nodes,
                                S=S, eta=eta, final_noise=final_noise,
                                chunk=None, gen=gen, space=space,
                                recon=recon))
        return torch.cat(outs, dim=0)

    fx_t = fx.repeat_interleave(S, dim=0)
    gx_t = gx.repeat_interleave(S, dim=0)
    z = torch.randn(fx_t.shape, device=device, dtype=fx.dtype, generator=gen)
    for k, n_cur in enumerate(nodes):
        a_cur = abar[n_cur]
        if space == "residual":
            y_t = torch.sqrt(gx_t) * z          # D3U: net sees the RESIDUAL
        else:
            y_t = fx_t + torch.sqrt(gx_t) * z   # DiffPTS: net sees Y
        tt = torch.tensor([n_cur], device=device, dtype=torch.long)
        dd = torch.tensor([deltas[k]], device=device, dtype=torch.long)
        eps = eps_fn(y_t, fx_t, gx_t, tt, dd)
        z0 = (z - math.sqrt(max(1.0 - float(a_cur), 0.0)) * eps) / math.sqrt(float(a_cur))
        if k == len(nodes) - 1:
            z = z0                       # clean estimate -> final sample
        else:
            a_nxt = abar[nodes[k + 1]]
            if eta > 0.0:
                # DDIM noise level (Song et al., 2021) for the jump t -> s with
                # abar_s = a_nxt > abar_t = a_cur:
                #   sigma = eta * sqrt((1-abar_s)/(1-abar_t)) * sqrt(1 - abar_t/abar_s)
                sig = eta * math.sqrt(max((1.0 - float(a_nxt)) / max(1.0 - float(a_cur), 1e-12), 0.0)) \
                    * math.sqrt(max(1.0 - float(a_cur) / float(a_nxt), 0.0))
                var = max(1.0 - float(a_nxt) - sig * sig, 0.0)
            else:
                var = max(1.0 - float(a_nxt), 0.0)
                sig = 0.0
            z = math.sqrt(float(a_nxt)) * z0 + math.sqrt(var) * eps
            if sig > 0.0:
                z = z + sig * torch.randn(z.shape, device=device,
                                          dtype=z.dtype, generator=gen)
    if final_noise > 0.0:
        z = z + final_noise * torch.randn(z.shape, device=device,
                                          dtype=z.dtype, generator=gen)
    c = torch.sqrt(gx_t) * z
    return recon(c, fx_t, gx_t) if recon is not None else fx_t + c


# --------------------------------------------------------------------------- #
class DeltaConditionalLinear(nn.Module):
    """ConditionalLinear + zero-initialised step-size (delta) modulation.

        out = gamma(t) * out * (1 + delta_embed(delta))

    `delta_embed` is zero-initialised, so a freshly built student is
    BIT-IDENTICAL to the teacher (the delta contributes exactly 1).
    """

    def __init__(self, num_in, num_out, n_steps):
        super().__init__()
        self.num_out = num_out
        self.lin = nn.Linear(num_in, num_out)
        self.embed = nn.Embedding(n_steps, num_out)
        self.embed.weight.data.uniform_()
        self.delta_embed = nn.Embedding(n_steps, num_out)
        nn.init.zeros_(self.delta_embed.weight)

    def forward(self, x, t, delta=None):
        out = self.lin(x)
        b = t.shape[0]
        gamma = self.embed(t).view(b, -1, self.num_out)
        out = gamma * out
        if delta is not None:
            d = self.delta_embed(delta).view(b, -1, self.num_out)
            out = out * (1.0 + d)
        return out


class DeltaGuidedModel(nn.Module):
    """Drop-in replacement for src/layer/denoise.py::ConditionalGuidedModel."""

    def __init__(self, diff_steps, enc_in):
        super().__init__()
        n_steps = diff_steps + 1
        data_dim = enc_in * 3
        self.lin1 = DeltaConditionalLinear(data_dim, 128, n_steps)
        self.lin2 = DeltaConditionalLinear(128, 128, n_steps)
        self.lin3 = DeltaConditionalLinear(128, 128, n_steps)
        self.lin4 = nn.Linear(128, enc_in)
        self.sigma_lin = nn.Linear(128, enc_in)

    def forward(self, x, y_t, y_0_hat, g_x, t, delta=None):
        eps_pred = torch.cat((y_t, y_0_hat, g_x), dim=-1)
        eps_pred = F.softplus(self.lin1(eps_pred, t, delta))
        eps_pred = F.softplus(self.lin2(eps_pred, t, delta))
        eps_pred = F.softplus(self.lin3(eps_pred, t, delta))
        eps_pred, sigma = self.lin4(eps_pred), F.softplus(
            self.sigma_lin(F.softplus(eps_pred)))
        return eps_pred, sigma


def student_from_teacher(teacher_guided, diff_steps, enc_in):
    """Build a DeltaGuidedModel and load the teacher's weights (strict on the
    shared parameters, zero-init on the new delta embeddings)."""
    st = DeltaGuidedModel(diff_steps, enc_in)
    sd = teacher_guided.state_dict()
    own = st.state_dict()
    shared = {k: v for k, v in sd.items() if k in own and not k.endswith(
        "delta_embed.weight")}
    missing = [k for k in own if k not in shared]
    st.load_state_dict(shared, strict=False)
    assert all(k.endswith("delta_embed.weight") for k in missing), missing
    return st


@torch.no_grad()
@torch.no_grad()
def z_chain_prefixes(eps_fn, fx, gx, abar, nodes, S=100, gen=None, space="y"):
    """Run the chain and return the cloud AFTER every node (prefix clouds).

    Returns a list of length len(nodes); element k is the (B*S, O, N) tensor of
    samples in Y space after the k-th node.  This is what makes the chain
    anytime: every prefix is a calibrated predictive distribution.
    """
    device = fx.device
    B = fx.shape[0]
    deltas = deltas_of(nodes)
    fx_t = fx.repeat_interleave(S, dim=0)
    gx_t = gx.repeat_interleave(S, dim=0)
    z = torch.randn(fx_t.shape, device=device, dtype=fx.dtype, generator=gen)
    pref = []
    for k, n_cur in enumerate(nodes):
        a_cur = abar[n_cur]
        if space == "residual":
            y_t = torch.sqrt(gx_t) * z
        else:
            y_t = fx_t + torch.sqrt(gx_t) * z
        tt = torch.tensor([n_cur], device=device, dtype=torch.long)
        dd = torch.tensor([deltas[k]], device=device, dtype=torch.long)
        eps = eps_fn(y_t, fx_t, gx_t, tt, dd)
        z0 = (z - math.sqrt(max(1.0 - float(a_cur), 0.0)) * eps) / math.sqrt(float(a_cur))
        if k == len(nodes) - 1:
            z = z0
        else:
            a_nxt = abar[nodes[k + 1]]
            z = math.sqrt(float(a_nxt)) * z0 + math.sqrt(max(1.0 - float(a_nxt), 0.0)) * eps
        pref.append(fx_t + torch.sqrt(gx_t) * z)
    return pref
