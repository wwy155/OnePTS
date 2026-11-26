"""Robust accessor for the DiffPTS denoiser network.

Upstream `src/models/DiffPTS.py` spells the attribute `diffussion_model`
(triple-s typo).  The base project's own harness (`opt/context_cache/ctx_cache.py`)
resolves both spellings defensively; we do the same so our scripts stay valid
if upstream ever fixes the typo.
"""


def denoiser(model):
    for name in ("diffussion_model", "diffusion_model"):
        m = getattr(model, name, None)
        if m is not None:
            return m
    raise AttributeError(
        "DiffPTS model exposes neither 'diffussion_model' nor 'diffusion_model'")
