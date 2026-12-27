"""Steps every kind of target shares: load the stacks, even sky, line up the colours, balance them, find the stars."""
import json
import os

import numpy as np
from astropy.io import fits
from scipy import ndimage as nd

from .cluster import align_colours
from .frames import mad
from .stack import star_flux
from .tools import g, parallel, star_width

STAR_COLOUR = (1.03, 0.96)                        # red/green and blue/green of the typical field star
MILKY_WAY = (1.16, 0.81)                          # the same near the Milky Way, where dust reddens the stars


def load(t):
    d = t.out + "/stacks/"
    if not os.path.exists(d + "G.fit"):
        raise SystemExit("Run the stack stage first (R, G and B or a colour camera are needed).")
    get = lambda c: fits.getdata(f"{d}{c}.fit").astype("f4") if os.path.exists(f"{d}{c}.fit") else None
    flats = "flats"
    if os.path.exists(d + "info.json"):
        with open(d + "info.json") as f:
            q = json.load(f)
        flats = q.get("flat_kind", "flats" if q["flats"] else "none")
    return np.stack([get(c) for c in "RGB"]), get("L"), get("Ha"), get("overexposed") > 0, flats


def is_mono(t):
    """Stacks of a mono camera have finer noise and sharper stars than those of a colour camera."""
    p = t.out + "/stacks/info.json"
    if not os.path.exists(p):
        return False
    with open(p) as f:
        return bool(json.load(f).get("mono", False))


def load_stars(t):
    """Star stacks of a comet: the same frames without the comet."""
    get = lambda c: fits.getdata(f"{t.out}/stacks/stars_{c}.fit").astype("f4")
    return np.stack([get(c) for c in "RGB"]), get("L") if os.path.exists(f"{t.out}/stacks/stars_L.fit") else None


def binned(a, b, p):
    h, w = a.shape[0] // b, a.shape[1] // b
    return np.percentile(a[:h * b, :w * b].reshape(h, b, w, b).transpose(0, 2, 1, 3).reshape(h, w, -1), p, -1).astype("f4")


def grow(m, shape, b, order=1):
    """Binned map back to full size."""
    if order == 0:
        a = np.repeat(np.repeat(m, b, 0), b, 1)[:shape[0], :shape[1]]
        return np.pad(a, ((0, shape[0] - a.shape[0]), (0, shape[1] - a.shape[1])), mode="edge")
    y, x = ((np.arange(n) + .5) / b - .5 for n in shape)
    return nd.map_coordinates(m.astype("f4"), np.meshgrid(y, x, indexing="ij"), order=order, mode="nearest").astype("f4")


def sky_fit(a, skip, order=2, b=32, percent=40):
    """Smooth sky from the parts without the object; `skip` is binned b x b."""
    B = binned(a, b, percent)
    h, w = B.shape
    yy, xx = np.mgrid[:h, :w]
    P = np.stack([(xx / w * 2 - 1) ** i * (yy / h * 2 - 1) ** j for i in range(order + 1) for j in range(order + 1 - i)], -1)
    ok = ~skip
    for _ in range(8):
        k = np.linalg.lstsq(P[ok], B[ok], rcond=None)[0]
        r = B - P @ k
        s = mad(r[ok])
        ok = ~skip & (r < 2 * s) & (r > -3 * s)
    return grow(P @ k, a.shape, b), r


def object_mask(L, order, start=None):
    """Finds everything extended (galaxies, halos) in the whole field; mask and sky improve each other."""
    H, W = L.shape
    skip = np.zeros((H // 32, W // 32), bool) if start is None else start
    first = skip.copy()
    for _ in range(5):
        sky, _ = sky_fit(L, skip, order)
        s = g(nd.median_filter(g(L - sky, 2)[::8, ::8], 13), 3)
        s = s[:H // 32 * 4, :W // 32 * 4].reshape(H // 32, 4, W // 32, 4).mean((1, 3))
        e = mad(s[~skip])
        new = nd.binary_dilation(nd.binary_opening(s > np.median(s[~skip]) + 3 * e), iterations=3) | first
        if new.mean() > .6:
            break
        skip = new
    return skip


def expected_star(t):
    """Expected field star colour, from the distance to the Milky Way plane."""
    if not t.obj:
        return STAR_COLOUR
    a, d = np.radians(t.obj["ra"] - 192.86), np.radians(t.obj["dec"])
    p = np.radians(27.13)
    lat = np.degrees(np.arcsin(np.sin(d) * np.sin(p) + np.cos(d) * np.cos(p) * np.cos(a)))
    k = np.clip((30 - abs(lat)) / 20, 0, 1)
    return tuple(a + (b - a) * k for a, b in zip(STAR_COLOUR, MILKY_WAY))


def field_stars(I, a, full, skip=None, limit=25):
    """Clean, unsaturated stars; skip marks the object (full size)."""
    H, W = a.shape
    n, p = mad(a[::3, ::3]), g(a, 1.5)
    near = nd.maximum_filter(I.max(0), 25) > 42000
    ys, xs = np.where((p == nd.maximum_filter(p, 41)) & (p > limit * n) & ~near)
    ok = (np.minimum(xs, ys) > 40) & (xs < W - 40) & (ys < H - 40)
    if skip is not None:
        ok &= ~skip[ys, xs]
    pts = [(int(x), int(y)) for x, y in zip(xs[ok], ys[ok])]
    return pts[::len(pts) // 500 + 1]


def line_up(I, lum, log):
    """Red and blue (and L) land on slightly different places: the air bends each colour differently."""
    P, ref = (np.stack([*I, lum]), 3) if lum is not None else (I, 1)
    P, moved = align_colours(P, ref)
    log("   colours moved by " + ", ".join(f"{k} {d:.1f}" for k, d in zip("RGBL", moved)) + " pixels")
    return P[:3], (P[3] if lum is not None else None)


def balance(t, I, lum, pts, log, gains=False):
    """Colour balance from field stars, then one brightness image from all colours (and L)."""
    f = np.array([star_flux(c, pts, 9) for c in ([*I] + ([lum] if lum is not None else []))]) if len(pts) >= 12 else None
    kr = kb = kl = 1.
    if f is None:
        log("   WARNING: too few stars for a colour balance")
    else:
        f = f[:, (f > 0).all(0)]
        e = expected_star(t)
        kr, kb = e[0] / np.median(f[0] / f[1]), e[1] / np.median(f[2] / f[1])
    I = np.stack([I[0] * kr, I[1], I[2] * kb])
    P = [*I]
    if lum is not None:
        if f is not None:
            kl = 1 / np.median(f[3] / (f[0] * kr + f[1] + f[2] * kb) * 3)
        P.append(lum * kl)
    w = np.array([mad(c[::3, ::3]) for c in P]) ** -2.
    L = np.zeros(I[0].shape, "f4")
    for c, k in zip(P, w / w.sum()):
        L += np.float32(k) * c
    n, blur = float(mad(L[::3, ::3])), star_width(L, pts)
    log(f"   colour balance from {len(pts)} stars: red x{kr:.2f} blue x{kb:.2f}; star blur {blur:.1f} px; noise {n:.1f}")
    return (I, L, n, blur, (kr, 1., kb, kl)) if gains else (I, L, n, blur)


def discs(shape, ys, xs, radii):
    hard = np.zeros(shape, bool)
    for y, x, q in zip(ys, xs, radii):
        a = int(q) + 1
        y0, x0 = max(y - a, 0), max(x - a, 0)
        Y, X = np.ogrid[y0:min(y + a + 1, shape[0]), x0:min(x + a + 1, shape[1])]
        hard[y0:y + a + 1, x0:x + a + 1] |= (Y - y) ** 2 + (X - x) ** 2 < q * q
    return hard
