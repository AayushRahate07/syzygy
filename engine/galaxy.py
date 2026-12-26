"""Galaxies: one, or a whole field of them. Dark even sky, faint glow pushed down, unburnt cores."""
import numpy as np
from scipy import ndimage as nd

from . import prepare as pr
from .frames import mad
from .tools import asinh, colour_ratio, deconvolve, filler, g, parallel, tint, wavelet_clean

LUM = np.array([.3, .59, .11], "f4")


def level_edges(a, big, reach=420):
    """The outermost strips can be slightly darker or brighter: one smooth profile per side."""
    for turn in range(4):
        v, m = np.rot90(a, turn), np.rot90(big, turn)     # views: a itself is changed
        b = np.where(m[:2 * reach, ::4], np.nan, v[:2 * reach, ::4])
        b = b.reshape(2 * reach // 20, 20, -1).transpose(0, 2, 1).reshape(2 * reach // 20, -1)
        if np.isfinite(b).mean(1).min() < .2:
            continue
        p = np.nanpercentile(b, 45, 1)
        p = nd.gaussian_filter1d(p - np.median(p[reach // 20:]), 1) * np.clip(2 - 2 * np.arange(len(p)) * 20 / reach, 0, 1)
        v -= np.interp(np.arange(v.shape[0]), np.arange(len(p)) * 20 + 10, p, right=0)[:, None].astype("f4")


def giants(big):
    """Large galaxies on the 8x binned grid."""
    lab, _ = nd.label(big[::8, ::8])
    area = np.bincount(lab.ravel())
    area[0] = 0
    return np.isin(lab, np.where(area > .02 * lab.size)[0])


def level_sky(a, big, n):
    """Take out slow drifts of the sky far from the large galaxies; their halos, stars and small galaxies stay."""
    low = nd.median_filter(a[::8, ::8], 9)
    source = nd.binary_dilation(low - nd.median_filter(low, 41) > .5 * n, iterations=4)
    ok = (~big[::8, ::8] & ~source).astype("f4")
    low = np.clip(low - np.median(low[ok > 0]), -2 * n, 2 * n)
    d = g(low * ok, 30) / np.maximum(g(ok, 30), 1e-3)
    d = d * np.clip((nd.distance_transform_edt(~giants(big)) * 8 - 120) / 400, 0, 1)
    a -= pr.grow(d, a.shape, 8)
    # nothing is darker than the empty sky: what is left of dust shadows is lifted to it
    low = nd.median_filter(a[::8, ::8], 11)
    dip = np.minimum(low - np.median(low[ok > 0]) + .15 * n, 0) * ok
    a -= pr.grow(g(dip, 1.5), a.shape, 8)


def level_colour(I, C, n, big, smooth):
    """The sky gradients of the colours differ a little, which tints faint halos on one side. A large elliptical
    has one even colour, so R - k*G must be zero both in its halo and in the sky."""
    c = np.stack([nd.median_filter(a[::8, ::8], 7) for a in C])
    B = big[::8, ::8]
    c -= np.array([np.median(a[~B]) for a in c])[:, None, None]
    sn = c.mean(0) / n
    body = smooth & (sn > 7) & (sn < 25)
    if body.sum() < 300:
        return
    use = np.where(smooth, sn < 7, ~B & (sn < 1))
    h, w = sn.shape
    yy, xx = np.mgrid[:h, :w]
    P = np.stack([(xx / w * 2 - 1) ** i * (yy / h * 2 - 1) ** j for i in range(5) for j in range(5 - i)], -1)
    for k in (0, 2):
        d = c[k] - float(np.median(c[k][body] / c[1][body])) * c[1]
        ok = use.copy()
        for _ in range(6):
            q = np.linalg.lstsq(P[ok], d[ok], rcond=None)[0]
            e = d - P @ q
            ok = use & (abs(e) < 2.5 * mad(e[ok]))
        m = pr.grow(P @ q, I.shape[1:], 8)
        I[k] -= m
        C[k] -= m


def separate(L, I, full, n, blur, big, pts, limit, log):
    """Star masks. Galaxy cores are broader than stars and stay; knots in spiral arms stay; faint points seen
    in one colour only are noise and are removed."""
    H, W = L.shape
    a1, a3, a8 = g(L, 1.5), g(L, 3.2), g(L, 8)
    hp, ring = a1 - a8, a3 - a8
    e = mad(hp[::3, ::3])
    ys, xs = np.where((a1 == nd.maximum_filter(a1, 9)) & (hp > limit * e))
    peak = hp[ys, xs]
    ref = np.median([ring[y, x] / hp[y, x] for x, y in pts]) if pts else .4
    low = nd.median_filter(a1[::4, ::4], 15)
    glow = pr.grow(low, L.shape, 4)
    G = np.clip(glow[ys, xs], 0, None) / n
    broad = np.maximum(ring[ys, xs], 0) / peak > ref + np.where(peak / e > 12, .16, .28)
    burnt = nd.maximum_filter(full, 9)[ys, xs] | (peak > 15000)               # flat tops look broad, but are stars
    broad &= ~burnt

    # smooth (elliptical) or full of knots and arms (spiral)? decided by the relief compared with the glow
    lab, k = nd.label(nd.binary_opening(low > 8 * n, iterations=3))
    fine = nd.median_filter(a1[::4, ::4], 5)
    relief = abs(fine - g(fine, 6)) / np.maximum(low, n)
    cores = []
    spiral = np.zeros(low.shape, bool)
    smooth = np.zeros(low.shape, bool)
    for i in range(1, k + 1):
        m = lab == i
        if m.sum() < 60:
            continue
        cores += [(4 * q[0], 4 * q[1]) for q in np.argwhere(m & (low == nd.maximum_filter(low, 41)) & (low > 25 * n))]
        rough = float(np.median(relief[m]))
        (spiral if rough > .06 else smooth)[m] = True
        if m.sum() > 1500:
            log(f"   galaxy at ({4 * nd.center_of_mass(m)[1]:.0f}, {4 * nd.center_of_mass(m)[0]:.0f}): "
                f"{'arms and knots' if rough > .06 else 'smooth'} ({rough:.3f})")
    spiral = nd.binary_dilation(spiral, iterations=6)
    near = spiral[np.minimum(ys // 4, spiral.shape[0] - 1), np.minimum(xs // 4, spiral.shape[1] - 1)]
    star = ~broad & (peak / n > np.where(near, 1.5, .25) * G) & ~(near & (G > 4) & (peak / n < 60)) | burnt
    for y, x in cores:                                    # the middle of a galaxy is never a star, unless it is burnt out
        star &= (np.hypot(ys - y, xs - x) > 16) | burnt
    f = [g(c, 1.6) - g(c, 8) for c in I]
    two = np.sort([nd.maximum_filter(c, 5)[ys, xs] / mad(c[::3, ::3]) for c in f], 0)[1]
    speck = star & (two < 3.5) & (peak / e < 9)
    rad = np.clip(4.5 + 4.5 * np.log10(np.maximum(peak / n, 1)), 5, 24) * np.clip(blur / 2.2, .7, 1.5)
    real = pr.discs((H, W), ys[star & ~speck], xs[star & ~speck], rad[star & ~speck])
    hard = real | pr.discs((H, W), ys[speck], xs[speck], rad[speck])
    for y, x in zip(ys[star], xs[star]):
        if a1[y, x] > 300 * n and glow[y, x] < 8 * n:      # bright stars: their glow and spikes too
            y0, x0 = max(y - 220, 0), max(x - 220, 0)
            sl = (slice(y0, y + 221), slice(x0, x + 221))
            m, _ = nd.label(a1[sl] - glow[sl] > 3 * n)
            m = nd.binary_dilation(m == m[y - y0, x - x0], iterations=4) & (glow[sl] < 8 * n)
            hard[sl] |= m
            real[sl] |= m
    log(f"   {int((star & ~speck).sum())} stars, {int(speck.sum())} doubtful specks removed, "
        f"{int(broad.sum())} small galaxies kept, {int((near & ~star).sum())} knots kept in spiral arms")
    big_smooth = nd.zoom(smooth.astype("u1"), .5, order=0)[:big[::8, ::8].shape[0], :big[::8, ::8].shape[1]] > 0
    pad = [(0, a - b) for a, b in zip(big[::8, ::8].shape, big_smooth.shape)]
    halo = giants(big)
    lab, _ = nd.label(halo)                               # the whole halo of a smooth galaxy counts as smooth
    inside = np.unique(lab[np.pad(big_smooth, pad)])
    return hard, real, np.isin(lab, inside[inside > 0])


def develop(S, C, n, blur, big, empty, s, log, stars=None, green=False):
    """Starless linear picture S and its colours C to the finished object: clean, sharpen, stretch, colour."""
    C = C - np.array([np.median(c[empty][::7]) for c in C])[:, None, None]      # true zero of each colour
    jobs = [S] + ([deconvolve(S, n, blur, s["sharpen_steps"])] if s["sharpen_steps"] else [])
    clean, *sharp = parallel(lambda a: wavelet_clean(a, empty, s["noise"]), jobs, 2)
    sn = g(clean, 4) / n
    al = np.clip((sn - 5) / 15, 0, 1)
    if sharp:
        clean = clean * (1 - al) + np.maximum(sharp[0], np.minimum(.88 * g(clean, 4), clean)) * al    # no dark beads
    clean = clean + s["grain"] * (1 - al) * (S - clean)   # a perfectly smooth sky breaks into visible steps
    clean = clean - np.median(clean[empty][::7])

    # brightness: arcsinh curve through the object's typical level, cores kept below white
    body = (sn > 8) & big
    if stars is not None:
        body &= ~nd.binary_dilation(stars, iterations=6)
    light = nd.median_filter(clean[::3, ::3], 5)[body[::3, ::3]] / n          # without stars and knots
    ref, core = (float(np.percentile(light, q)) for q in (65, 99.95)) if light.size > 300 else (20., 100.)
    soft, gam, sky = s["stretch_soft"], s["glow_gamma"], s["sky_brightness"]
    curve = lambda x, top: (np.maximum(np.arcsinh(x / soft) / np.arcsinh(top / soft), 0) + .02) ** gam
    lo, hi = np.log(ref * 1.05), np.log(1e6)
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if curve(ref, np.exp(m)) > s["object_level"] else (lo, m)
    top = max(float(np.exp(lo)), s["core_protection"] * core)
    log(f"   galaxy light: typical {ref:.0f}x, core {core:.0f}x noise -> white at {top:.0f}x")
    v = asinh(np.clip(clean, -soft * n, None), soft * n, top * n)
    m = np.clip((g(clean, 8) / n - 2) / 8, 0, 1)
    for width, amount in ((5, s["contrast_small"]), (14, s["contrast_medium"]), (40, s["contrast_large"])):
        if amount:
            e = v - g(v, width)
            v = v + amount * m * np.where(e < 0, (.4 if width < 10 else .8) * e, np.minimum(e, .1))
    v = sky + (1 - sky) * np.where(v > 0, ((np.maximum(v, 0) + .02) ** gam - .02 ** gam) / (1.02 ** gam - .02 ** gam),
                                   v * gam * .02 ** (gam - 1))
    v = np.clip(v, .4 * sky, None)
    v = np.where(v > .7, .7 + .3 * np.tanh((v - .7) / .3), v)

    # colour, smoothed more where the light is faint
    wide = g(clean, 12) / n
    a, b, c = np.clip((sn - 10) / 25, 0, 1), np.clip((sn - 3) / 8, 0, 1), np.clip((wide - 1.2) / 3, 0, 1)
    A = np.maximum(np.stack(parallel(lambda z: g(z, 2.5) * a + (1 - a) * (
        g(z, 7) * b + (1 - b) * (g(z, 22) * c + (1 - c) * g(z, 50))), C, 3), -1), 0)
    if not green:                                         # starlight is never green; the gas of a comet is
        A[..., 1] = np.clip(A[..., 1], A[..., ::2].min(-1), A[..., ::2].max(-1))
    fade = np.clip((g(clean, 20) / n - .3) / 2, 0, 1)
    fade = (fade * fade * (3 - 2 * fade))[..., None]
    q = np.clip(colour_ratio(A, .5 * n, s["saturation"]), *((.35, 1.7) if green else (.6, 1.45)))
    return tint(v, 1 + (q - 1) * fade), body


def render(t, s, log):
    I, lum, _, full, flats = pr.load(t)
    H, W = full.shape
    order = 4 if flats == "none" else 2
    skip = pr.object_mask(I.mean(0) if lum is None else lum, order)
    log(f"   sky measured on {100 * (~skip).mean():.0f}% of the field (flats: {flats})")
    planes = parallel(lambda c: c - pr.sky_fit(c, skip, order)[0], [*I] + ([lum] if lum is not None else []))
    big = pr.grow(skip, (H, W), 32, 0)
    for c in planes:
        level_edges(c, big)
        level_sky(c, big, mad(c[::3, ::3]))
    I, lum = np.stack(planes[:3]), planes[3] if lum is not None else None
    I, lum = pr.line_up(I, lum, log)
    pts = pr.field_stars(I, I[1] if lum is None else lum, full, big)
    I, L, n, blur = pr.balance(t, I, lum, pts, log)
    hard, real, smooth = separate(L, I, full, n, blur, big, pts, s["star_limit"], log)
    fill = filler(hard)
    C = np.stack(parallel(fill, [*I], 3))
    level_colour(I, C, n, big, smooth)
    S = fill(L)

    empty = ~hard & ~big
    obj, body = develop(S, C, n, blur, big, empty, s, log, real)

    # stars: gentle stretch keeps them small; one even colour per star
    fine = g(L, .6)
    star = np.clip(fine - fill(fine), 0, None) * g(real.astype("f4"), 1)
    sl = asinh(np.clip(star - 1.5 * n, 0, None), s["star_soft"] * n, 3500 * n) * s["star_strength"]
    A = np.stack(parallel(lambda i: g(np.clip(I[i] - C[i], 0, None), 2.4 * blur), range(3), 3), -1)
    A[..., 1] = np.clip(A[..., 1], A[..., ::2].min(-1), A[..., ::2].max(-1))       # never purple or green
    white = g(nd.binary_dilation(full, iterations=3).astype("f4"), 3)[..., None]
    q = 1 + (colour_ratio(A, .3 * n, s["star_saturation"]) - 1) * (1 - white)
    out = (1 - (1 - obj) * (1 - tint(sl, q))).astype("f4")
    k = np.argmax(np.bincount(nd.label(body[::8, ::8])[0].ravel())[1:]) + 1 if body.any() else 0
    cy, cx = (8 * z for z in nd.center_of_mass(nd.label(body[::8, ::8])[0] == k)) if k else (H / 2, W / 2)
    return out, (cx, cy), empty, body & ~hard
