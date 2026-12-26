"""Nebulae taken through gas filters only: hydrogen (Ha), oxygen (OIII) and sulphur (SII).

Two colour styles: "natural" shows each gas close to its real colour (hydrogen red, sulphur deeper red, oxygen
teal); "hubble" is the well-known false-colour style (sulphur red, hydrogen green, oxygen blue)."""
import os

import numpy as np
from astropy.io import fits
from scipy import ndimage as nd

from . import prepare as pr
from .cluster import align_colours
from .frames import NARROW, mad
from .nebula import cleaned, contrast, star_mask
from .stack import star_flux
from .tools import asinh, colour_ratio, filler, g, parallel, star_width, tint

# colour of each gas, and its weight in the mix
NATURAL = dict(Ha=((.95, .28, .26), 1.), SII=((.85, .13, .07), .25), OIII=((.14, .74, .82), .8))
HUBBLE = dict(SII=((1., .42, .12), .9), Ha=((.88, .68, .26), 1.), OIII=((.12, .48, .92), 1.))


def available(t):
    return [c for c in NARROW if os.path.exists(f"{t.out}/stacks/{c}.fit")]


def level(a, n):
    """Brightness of the darkest smooth part of the field: a nebula may cover nearly everything else."""
    low = nd.median_filter(pr.binned(a, 16, 40), 9)
    return float(np.percentile(low, 3))


def stretch(clean, n, s, goal):
    """0-1 picture of one gas: sky at `goal`, its bright parts at the same level as those of the other gases."""
    wide = g(clean, 6)[::4, ::4]
    sky = float(np.percentile(wide, 3))
    ref = max(float(np.percentile(wide, 97)) - sky, 6 * n)
    soft = max(s["stretch_soft"] * n, .06 * ref)
    v = np.arcsinh(np.clip(clean - sky + .5 * n, 0, None) / soft) / np.arcsinh(ref / soft) * 1.35 * s["object_level"]
    return goal + (1 - goal) * v, sky, ref


def colours(view, detail, s, log):
    """Brightness comes from all gases together, colour from which gas is strong at each place compared with the
    rest of the picture. Simply adding the gases would turn everything pale where they overlap."""
    hubble = s["hubble"] > .5 and len(view) == 3
    log("   colours: " + ("hubble style (false colour)" if hubble else "natural"))
    share = {c: k for c, k in (("Ha", 1.), ("OIII", .55), ("SII", .25)) if c in view}
    light = sum(k * np.clip(view[c], 0, 1.6) for c, k in share.items()) / sum(share.values())
    light = light + .55 * detail                                       # the other gases are smoother: sharpen with the leader
    light = np.clip(light, 0, None) ** s["glow_gamma"]                 # faint gas back, so that the bright parts stand out
    table = HUBBLE if hubble else NATURAL
    part = {}
    for c in view:
        v = np.clip(g(view[c], 2.5), 0, None) + .03
        part[c] = (v / np.median(v[::8, ::8])) ** (2.2 if hubble else 2.6) * table[c][1]
    total = sum(part.values())
    col = sum((part[c] / total)[..., None] * np.array(table[c][0], "f4") for c in view)
    lum = np.array([.3, .59, .11], "f4")
    q = col / (col @ lum)[..., None]
    sky = s["sky_brightness"]
    fade = np.clip(g(light, 6) / .10, 0, 1)[..., None]                 # the darkest places stay neutral
    v = sky + (1 - sky) * light
    v = np.where(v > .7, .7 + .3 * np.tanh((v - .7) / .3), v).astype("f4")
    return tint(v, 1 + (q - 1) * 1.2 * s["saturation"] * fade), light


def render(t, s, log):
    names = available(t)
    get = lambda c: fits.getdata(f"{t.out}/stacks/{c}.fit").astype("f4")
    full = get("overexposed") > 0
    H, W = full.shape
    P = np.stack([get(c) for c in names])
    none = np.zeros((H // 32, W // 32), bool)
    P = np.stack(parallel(lambda c: c - pr.sky_fit(c, none, 1, percent=20)[0], [*P], 3))   # a plane only: the gas stays
    P, moved = align_colours(P, 0)
    log("   filters moved by " + ", ".join(f"{c} {d:.1f}" for c, d in zip(names, moved)) + " pixels")
    n = np.array([mad((c - nd.median_filter(c, 3))[::3, ::3]) * 1.15 for c in P])
    pts = pr.field_stars(P, P[0], full)
    f = np.array([star_flux(c, pts, 9) for c in P])
    f = f[:, (f > 0).all(0)]
    gain = np.median(f[0] / f, 1) if f.shape[1] >= 12 else np.ones(len(P))
    blur = star_width(P[0], pts)
    log(f"   {len(pts)} field stars, star blur {blur:.1f} px; noise " + ", ".join(f"{c} {k:.1f}" for c, k in zip(names, n)))

    # stars are equally bright in all filters once scaled, gas is not: find them in the sum
    w = 1 / (n * gain) ** 2
    L = np.tensordot((w / w.sum() * gain).astype("f4"), P, 1)
    nl = float(mad((L - nd.median_filter(L, 3))[::3, ::3]) * 1.15)
    hard, count = star_mask(L, nl, full, s["star_limit"] * 2.2)
    log(f"   {count} stars separated ({100 * hard.mean():.0f}% of the picture)")
    fill = filler(hard)
    C = parallel(fill, [*P], 3)
    calm = ~hard
    view = {}
    signal = {c: float(np.percentile(g(a, 4)[::4, ::4], 97) - np.percentile(g(a, 4)[::4, ::4], 3)) / k for c, a, k in zip(names, C, n)}
    leader = max(signal, key=signal.get)                               # the cleanest gas carries the fine detail
    fine = dict(s, noise=.5 * s["noise"], sharpen_steps=s["sharpen_steps"] + 3, contrast_small=.35, contrast_medium=.32)
    detail = 0.
    for c, a, k in zip(names, C, n):
        z = fine if c == leader else s
        clean, sn = cleaned(a, calm, k, blur, hard, z, *((2, 10) if c == leader else (6, 25)))
        clean = np.maximum(clean, g(clean, 10) - 2.5 * k) if c != leader else clean       # no dark pits
        v, sky, ref = stretch(clean, k, s, 0.)
        view[c] = contrast(v, np.clip((g(clean, 8) - sky) / k / 12, 0, 1), z)
        if c == leader:
            detail = view[c] - g(view[c], 5)
        log(f"   {c}: gas up to {ref / k:.0f}x noise above the darkest sky")
    del C

    obj, grey = colours(view, detail, s, log)

    # stars: close to white; warmer or cooler by how they shine in red and in teal light
    fine = g(L, .5)
    star = np.clip(fine - fill(fine) - 1.2 * nl, 0, None) * g(hard.astype("f4"), .8)
    sl = asinh(star, s["star_soft"] * nl, 4000 * nl) * s["star_strength"]
    red = P[0] * gain[0]
    teal = P[names.index("OIII")] * gain[names.index("OIII")] if "OIII" in names else red
    core = np.minimum(star, 40000) + 1e-3
    spread = g(core, 6) + 1e-3
    q = [g(np.clip(c - fill(c), 0, None) * core, 6) / spread for c in (red, teal)]
    Q = np.stack([q[0], (q[0] + q[1]) / 2, q[1]], -1)
    white = g(nd.binary_dilation(full, iterations=2).astype("f4"), 3)[..., None]
    layer = tint(sl, 1 + (colour_ratio(Q, 2 * nl, s["star_saturation"]) - 1) * (1 - white))
    out = (1 - (1 - obj) * (1 - layer)).astype("f4")
    bright = g(grey.astype("f4"), 20)
    return out, (W / 2, H / 2), (bright < np.percentile(bright[::8, ::8], 8)) & ~hard, (bright > np.percentile(bright[::8, ::8], 70)) & ~hard
