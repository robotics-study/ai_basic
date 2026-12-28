"""Reference results of the generative modules for document/scripts/check-parity.mjs.

    python -m ai.generative.export_golden
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import numpy as np

from ai.core import Params, load_weights
from ai.foundations.rng import Rng
from ai.generative import diffusion, flow, planar, unet, vae
from ai.generative.vae import part

DOCS = Path(__file__).resolve().parents[3] / "document"
TARGET = DOCS / "scripts/golden_generative.json"
KINDS: tuple[planar.Kind, ...] = get_args(planar.Kind)


def weights(name: str) -> Params:
    return load_weights(DOCS / f"src/weights/{name}.bin")[0]


def vae_golden() -> dict[str, object]:
    pixels = np.array(json.loads((DOCS / "src/data/digits.json").read_text())[3])
    x = (pixels > 127).astype(float)
    p = weights("digits_vae_1")
    mean, logvar = vae.encode(p, x[None])
    e = vae.evidence(p, vae.tabulate(p), x)
    z = Rng(3).normals(20).reshape(-1, 2)
    return {"digit": 3, "encoder": [*mean[0].tolist(), *logvar[0].tolist()],
            "decoder": vae.decode(p, mean)[0].tolist(),
            "evidence": [e.reconstruction, e.kl, e.log_px, e.elbo, e.gap],
            "aggregate": vae.aggregate(p["test.mean"], p["test.logvar"], z).tolist()}


def planar_golden() -> dict[str, object]:
    x = Rng(4).normals(20).reshape(-1, 2)
    return {kind: [*planar.draw(kind, 10, Rng(5)).ravel().tolist(),
                   *planar.density(kind, x, 0.6, 0.8).tolist(),
                   *planar.noise(kind, x, 0.6, 0.8).ravel().tolist()] for kind in KINDS}


def diffusion_golden() -> dict[str, object]:
    x = Rng(6).normals(20).reshape(-1, 2)

    def noise(at: np.ndarray, t: float) -> np.ndarray:
        kept = float(diffusion.keep(t))
        return planar.noise("rim", at, np.sqrt(kept), np.sqrt(1 - kept))

    out: dict[str, object] = {
        f"sample {eta}": np.ravel(diffusion.sample(noise, x, 12, eta, Rng(7))).tolist()
        for eta in (0, 1)}
    eps = noise(x, 0.4)
    out["steps"] = [*diffusion.diffuse(x, eps, 0.4).ravel().tolist(),
                    *diffusion.euler(x, eps, 0.4, 0.35).ravel().tolist(),
                    *diffusion.guided(x, eps, 1.5).ravel().tolist(),
                    diffusion.posterior_std(0.4, 0.35), diffusion.bound_weight(0.4, 0.35)]
    return out


def unet_golden() -> dict[str, object]:
    p = weights("digits_unet")
    x = Rng(8).normals(784).reshape(1, 1, 28, 28)
    out: dict[str, object] = {}
    for label in (3, unet.NO_CLASS):
        a = unet.forward(p, x, np.array([0.3]), np.array([label]))
        out[f"out {label}"] = a["out"].ravel().tolist()
        # The largest activation of each block is enough to find the first block that differs.
        out[f"blocks {label}"] = [float(np.abs(v).max()) for v in a.values()]
    return out


def flow_golden() -> dict[str, object]:
    p = weights("flow_rectified")
    x = Rng(9).normals(10).reshape(-1, 2)
    out: dict[str, object] = {}
    for kind in KINDS:
        fields = {"linear": flow.linear(kind), "curved": flow.curved(kind),
                  "rectified": flow.learned(part(p, f"{kind}."))}
        for name, field in fields.items():
            path = flow.integrate(field, x, 8)
            out[f"{kind} {name}"] = [*np.ravel(path).tolist(), flow.straightness(path)]
    return out


def golden() -> dict[str, object]:
    return {"vae": vae_golden(), "planar": planar_golden(), "diffusion": diffusion_golden(),
            "unet": unet_golden(), "flow": flow_golden()}


if __name__ == "__main__":
    TARGET.write_text(json.dumps(golden()) + "\n")
