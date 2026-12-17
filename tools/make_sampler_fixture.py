"""Sampler golden: the PDD schedule driven by a stub model.

Copies tela-rocm/sampler.py's res_multistep (video stream only) and runs it over the image
model's pdd_sigmas with a deterministic stand-in for the network:

    velocity = 0.5 * x          ->  denoised = x - sigma * 0.5 * x

Usage: python tools/make_sampler_fixture.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import safetensors_fixture as sf  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reference" / "fixtures"
SIGMAS = [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724,
          0.23200887441635132, 0.0]


def _phi1(t: float) -> float:
    return math.expm1(t) / t


def _phi2(t: float) -> float:
    return (_phi1(t) - 1.0) / t


def res_multistep(x, step_fn, sigmas):
    old_denoised = None
    old_sigma_down = None
    for i in range(len(sigmas) - 1):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        denoised = step_fn(x, sigma)
        if sigma_next == 0.0 or old_denoised is None:
            dt = sigma_next - sigma
            x = x + (x - denoised) / sigma * dt
        else:
            t = -math.log(sigma)
            t_old = -math.log(old_sigma_down)
            t_next = -math.log(sigma_next)
            t_prev = -math.log(sigmas[i - 1])
            h = t_next - t
            c2 = (t_prev - t_old) / h
            phi1, phi2 = _phi1(-h), _phi2(-h)
            b1 = phi1 - phi2 / c2
            b2 = phi2 / c2
            decay = math.exp(-h)
            x = decay * x + h * (b1 * denoised + b2 * old_denoised)
        old_denoised = denoised
        old_sigma_down = sigma_next
    return x


def main() -> None:
    rng = np.random.default_rng(53)
    x0 = rng.normal(0, 1, size=(2, 24, 4, 4)).astype(np.float32)
    x = x0.copy()

    def step_fn(cur, sigma):
        # the network stand-in: velocity = 0.5 * x, so denoised = x - sigma * 0.5 * x
        vel = (0.5 * cur).astype(np.float32)
        return (cur - np.float32(sigma) * vel).astype(np.float32)

    out = res_multistep(x, step_fn, SIGMAS)
    path = OUT / "sampler.safetensors"
    sf.write(path, {
        "x0": ("F32", x0),
        "out": ("F32", out.astype(np.float32)),
    })
    print(f"x0 std={x0.std():.5f} -> out std={out.std():.5f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
