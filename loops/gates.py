"""Gated residual branch with a 'ghost' backward gate.

With alpha_t = 0 at init the added branch contributes exactly nothing, so every parameter
inside it (gamma_t, LoRA A/B, ...) would get exactly zero gradient at step 0. The ghost gate
keeps the forward value EXACTLY alpha*f (the bracket below is x - x.detach() == 0 bitwise)
while the backward pass sees an effective gate (alpha + eps).
"""
import torch


def gated(alpha, f, eps):
    """Return alpha*f in the forward pass; gradients flow as if the gate were alpha+eps."""
    out = alpha * f
    if eps and eps > 0:
        g = eps * f
        out = out + (g - g.detach())
    return out
