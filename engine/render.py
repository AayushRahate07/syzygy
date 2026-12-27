"""Stacks to finished picture: chooses the renderer for the kind of target and measures the result."""
import os

import numpy as np

from . import cluster, comet, galaxy, narrow, nebula
from . import prepare as pr
from .frames import mad
from .prepare import MILKY_WAY, STAR_COLOUR, expected_star  # noqa: F401  (older target scripts import from here)
from .stack import star_flux  # noqa: F401
from .tools import (asinh, colour_ratio, deconvolve, filler, g, parallel, refine_channels,  # noqa: F401
                    remove_gradient, star_width, tint, wavelet_clean)


def measure(out, empty, body, t):
    """Numbers a reviewer (person or LLM) can check."""
    v = out @ np.array([.3, .59, .11], "f4")
    e = np.where(empty)
    k = slice(None, None, max(1, len(e[0]) // 400000))
    sky, rgb = v[e][k], [out[..., i][e][k] for i in range(3)]
    b = 64
    h, w = v.shape[0] // b, v.shape[1] // b
    m = np.where(empty, v, np.nan)[:h * b, :w * b].reshape(h, b, w, b).transpose(0, 2, 1, 3).reshape(h, w, -1)[..., ::5]
    m = np.nanmedian(m, -1)[np.isfinite(m).mean(-1) > .3]
    return dict(sky_level=float(np.median(sky)), sky_noise=float(mad(sky)),
                sky_unevenness=float(np.ptp(np.percentile(m, [3, 97]))) if m.size else 0.,
                sky_colour_error=float(np.ptp([np.median(c) for c in rgb])),
                object_median=float(np.median(v[body])) if body.any() else 0.,
                object_p99=float(np.percentile(v[body], 99)) if body.any() else 0.,
                object_rgb=[float(np.median(out[..., i][body])) for i in range(3)] if body.any() else [0., 0., 0.],
                white_percent=float((out.min(-1) > .995).mean() * 100), black_percent=float((v < .004).mean() * 100))


def render(t, s, log):
    np.seterr(all="ignore")
    kind = {"galaxy": galaxy, "nebula": nebula, "cluster": cluster, "comet": comet,
            "globular": cluster, "open": cluster, "planetary": nebula}.get(t.kind, galaxy)
    if not os.path.exists(t.out + "/stacks/G.fit") and narrow.available(t):
        kind = narrow
    out, (cx, cy), empty, body = kind.render(t, s, log)
    H, W = empty.shape
    size = t.obj["size"] if t.obj else 12.
    R = min(size * 30 / (t.scale or 1.5) * 1.5, .42 * min(H, W))
    q = measure(out, empty, body, t)
    return out, (int(cx), int(cy), int(R)), {k: np.round(v, 4).tolist() for k, v in q.items()}
