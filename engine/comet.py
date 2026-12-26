"""Comets move against the stars, so the same frames are stacked twice: once following the comet (the stars drop
out as outliers) and once following the stars with the comet taken out. Both are put together at the end."""
import json

import numpy as np
from scipy import ndimage as nd

from . import prepare as pr
from .frames import mad
from .tools import asinh, colour_ratio, g, parallel, tint


# ---------------------------------------------------------------- while stacking
def minutes(frames):
    t = np.array([np.datetime64(r["date"][:23]) + np.timedelta64(int(r["exp"] * 500), "ms") for r in frames])
    return (t - t.min()) / np.timedelta64(1, "ms") / 6e4


def nucleus(w):
    """Brightest point of the brightest extended glow in a star-aligned frame."""
    H, W = w.shape
    s = np.nan_to_num(w[:H // 4 * 4, :W // 4 * 4].reshape(H // 4, 4, W // 4, 4).mean((1, 3)))
    s = nd.gaussian_filter(nd.median_filter(s, 9), 2)     # stars vanish, the coma stays
    s = s - nd.gaussian_filter(s, 60)
    s[:H // 32] = s[-H // 32:] = s[:, :W // 32] = s[:, -W // 32:] = -1e9
    y, x = (4 * int(v) + 2 for v in np.unravel_index(s.argmax(), s.shape))
    a = nd.gaussian_filter(np.nan_to_num(w[max(y - 60, 0):y + 61, max(x - 60, 0):x + 61]), 3)
    q = a[12:-12, 12:-12]
    p = np.clip(q - (q.max() - .25 * np.ptp(q)), 0, None)
    yy, xx = np.mgrid[:q.shape[0], :q.shape[1]]
    lab, _ = nd.label(p > 0)
    j, i = np.unravel_index(p.argmax(), p.shape)
    p = p * (lab == lab[j, i])                            # only the peak itself, not a star beside it
    return max(x - 60, 0) + 12 + (p * xx).sum() / p.sum(), max(y - 60, 0) + 12 + (p * yy).sum() / p.sum()


def track(used, work, scale, log):
    """Straight, steady motion fitted through all frames; returns the shift of each frame in whole pixels."""
    t = minutes(used)
    if len(used) < 4 or np.ptp(t) <= 0:
        raise SystemExit("A comet needs at least four frames taken at different times.")
    xy = []
    for i, r in enumerate(used):
        m = np.load(f"{work}/reg{i:04d}.npy", mmap_mode="r")
        xy.append(nucleus(np.asarray(m[1 if len(m) == 3 else 0], "f4")))
    xy, ok = np.array(xy), np.ones(len(t), bool)
    A = np.c_[np.ones(len(t)), t]
    for _ in range(6):
        k = np.linalg.lstsq(A[ok], xy[ok], rcond=None)[0]
        e = np.hypot(*(xy - A @ k).T)
        ok = e < max(4., 3 * np.median(e[ok]))
        if ok.sum() < max(4, .5 * len(t)):
            raise SystemExit("The comet could not be followed: its position jumps from frame to frame.")
    v = np.hypot(*k[1])
    log(f"   comet found in {ok.sum()} of {len(t)} frames, moving {v:.1f} pixels" + (f" ({v * scale:.1f} arcsec)" if scale else "")
        + f" per minute; typical error {np.median(e[ok]):.1f} pixels")
    middle = np.median(t)
    shift = np.round(np.outer(middle - t, k[1])).astype(int)
    return shift, (k[0] + k[1] * middle), A @ k


def even_sky(work, i, place):
    """Comets are often low in twilight, so the sky slope changes from frame to frame: level each one."""
    m = np.load(f"{work}/reg{i:04d}.npy", mmap_mode="r+")
    H, W = m.shape[1:]
    h, w = H // 32, W // 32
    near = np.hypot(*(np.mgrid[:h, :w] * 32. + 16 - np.array([place[1], place[0]])[:, None, None])) < .2 * min(H, W)
    for k in range(len(m)):
        a = np.asarray(m[k], "f4")
        edge = pr.binned((~np.isfinite(a)).astype("f4"), 32, 90) > 0
        m[k] = a - pr.sky_fit(np.nan_to_num(a), near | edge, 1)[0]
    m.flush()


def star_places(picture):
    """Stars of the star-aligned stack, with a radius that covers their glow."""
    a = g(picture, 2)
    hp = a - g(picture, 12)
    e = mad(hp[::3, ::3])
    ys, xs = np.where((a == nd.maximum_filter(a, 11)) & (hp > 5 * e))
    return xs, ys, np.clip(8 + 9 * np.log10(hp[ys, xs] / e / 3), 9, 40)


def moved(a, dx, dy, fill):
    """Shift by whole pixels, so nothing is blurred."""
    out = np.full_like(a, fill)
    H, W = a.shape[-2:]
    out[..., max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        a[..., max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


def follow(used, work, shift, path, stars, W):
    """Copies of the aligned frames that keep the comet in place, with the known stars left out. A star is only
    left out where the comet moved far enough for other frames to show what is behind it."""
    for i, r in enumerate(used):
        dx, dy = shift[i]
        m = np.load(f"{work}/reg{i:04d}.npy")
        xs, ys, rad = stars[r["ch"] if r["ch"] in stars else next(iter(stars))]
        same = [np.hypot(*(shift[i] - shift[j])) for j in range(len(used)) if j != i and used[j]["ch"] == r["ch"]]
        ok = (np.hypot(xs - path[i][0], ys - path[i][1]) > 45) & (len(same) >= 2 and rad * 2 < sorted(same)[0])
        m[:, pr.discs(m.shape[1:], ys[ok], xs[ok], rad[ok])] = np.nan
        np.save(f"{work}/com{i:04d}.npy", moved(m, dx, dy, np.nan))
        c = np.unpackbits(np.load(f"{work}/cut{i:04d}.npy"), axis=1, count=W)
        np.save(f"{work}/comcut{i:04d}.npy", np.packbits(moved(c, dx, dy, 0), axis=1))


def take_out(work, i, plane, shift, comet, q):
    """Remove the comet picture from one star-aligned frame."""
    m = np.load(f"{work}/reg{i:04d}.npy", mmap_mode="r+")
    m[plane] = m[plane] - moved(comet, -shift[0], -shift[1], 0.) / np.float32(4 * q)
    m.flush()


# ---------------------------------------------------------------- picture
def star_layer(t, I, L, n, blur, s, log):
    H, W = L.shape
    a = g(L, 1.5)
    hp = a - g(L, 9)
    e = mad(hp[::3, ::3])
    ys, xs = np.where((a == nd.maximum_filter(a, 11)) & (hp > 1.6 * s["star_limit"] * e))
    f = [g(c, 1.6) - g(c, 9) for c in I]
    seen = np.sort([nd.maximum_filter(c, 5)[ys, xs] / mad(c[::3, ::3]) for c in f], 0)[1]
    ok = seen > 4                                         # a real star shows in at least two colours
    ys, xs = ys[ok], xs[ok]
    p = hp[ys, xs] / n
    mask = pr.discs((H, W), ys, xs, np.clip(5 + 4.5 * np.log10(np.maximum(p, 1)), 6, 26) * np.clip(blur / 2.2, .8, 1.8))
    log(f"   {len(ys)} stars")
    star = np.clip(g(L, .6) - np.minimum(g(L, 25), 2 * n), 0, None) * g(mask.astype("f4"), 1.5)
    sl = asinh(np.clip(star - 1.5 * n, 0, None), s["star_soft"] * n, 3500 * n) * s["star_strength"]
    A = np.stack(parallel(lambda c: g(np.clip(c, 0, None) * mask, 2.4 * blur), [*I], 3), -1)
    A[..., 1] = np.clip(A[..., 1], A[..., ::2].min(-1), A[..., ::2].max(-1))
    return tint(sl, colour_ratio(A, .3 * n, s["star_saturation"]))


def render(t, s, log):
    from .galaxy import develop, level_sky
    I, lum, _, full, flats = pr.load(t)
    S, slum = pr.load_stars(t)
    H, W = full.shape
    with open(t.out + "/stacks/info.json") as f:
        cx, cy = json.load(f)["comet"]
    order = 2
    flat = lambda c, skip: c - pr.sky_fit(c, skip, order)[0]
    # stars first: they give the colour balance for both pictures
    none = np.zeros((H // 32, W // 32), bool)
    S = np.stack(parallel(lambda c: flat(c, none), [*S], 3))
    slum = flat(slum, none) if slum is not None else None
    pts = pr.field_stars(S, S[1] if slum is None else slum, full)
    S, SL, sn, blur, gain = pr.balance(t, S, slum, pts, log, gains=True)
    layer = star_layer(t, S, SL, sn, blur, s, log)
    # comet: large glow and tail are kept out of the sky fit
    near = np.hypot(*(np.mgrid[:H // 32, :W // 32] * 32. + 16 - np.array([cy, cx])[:, None, None])) < 260
    skip = pr.object_mask(I.mean(0) if lum is None else lum, order, near)
    planes = parallel(lambda c: flat(c, skip), [*I] + ([lum] if lum is not None else []))
    big = pr.grow(skip, (H, W), 32, 0)
    P = [c * np.float32(k) for c, k in zip(planes, gain)]
    for c in P:
        level_sky(c, big, mad(c[::3, ::3]))
    P = [c - np.median(c[~big][::7]) for c in P]
    w = np.array([mad(c[::3, ::3]) for c in P]) ** -2.
    L = np.tensordot((w / w.sum()).astype("f4"), np.stack(P), 1)
    n = float(mad((L - nd.median_filter(L, 3))[::3, ::3]) * 1.15)
    log(f"   comet at ({cx:.0f}, {cy:.0f}); sky measured on {100 * (~skip).mean():.0f}% of the field")
    obj, body = develop(L, np.stack(P[:3]), n, blur, big, ~big, s, log, green=True)
    return (1 - (1 - obj) * (1 - layer)).astype("f4"), (cx, cy), ~big & (layer.max(-1) < .01), body
