"""Nebulae. With an Ha stack the hydrogen light makes the picture and the colour frames add oxygen and stars;
without one, all colours together make it, for small nebulae and for crowded Milky Way fields alike."""
import numpy as np
from scipy import ndimage as nd

from . import prepare as pr
from .frames import mad
from .tools import asinh, colour_ratio, deconvolve, filler, g, parallel, tint, wavelet_clean


def star_mask(L, n, full, limit):
    """Round, compact peaks only: rims and dust edges of a nebula are not round."""
    H, W = L.shape
    t = g(L, 1.2)
    hp = t - g(L, 7)
    s = nd.median_filter(L[::4, ::4], 21)                  # local nebula brightness without stars
    local = t - pr.grow(s, (H, W), 4)
    ys, xs = np.where((t == nd.maximum_filter(t, 7)) & (hp > limit * n))
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.stack([hp[np.clip(np.round(ys + 6 * np.sin(q)).astype(int), 0, H - 1),
                        np.clip(np.round(xs + 6 * np.cos(q)).astype(int), 0, W - 1)] for q in a])
    p = hp[ys, xs]
    keep = np.percentile(ring, 70, axis=0) < .38 * p
    ys, xs, p = ys[keep], xs[keep], p[keep]
    hard = nd.binary_dilation(full, iterations=8) | pr.discs((H, W), ys, xs, np.clip(4.2 + 3.6 * np.log10(p / (9 * n)), 4.2, 20))
    for y, x, v in zip(ys, xs, p):
        if v > 900 * n:                                    # diffraction spikes and glow
            y0, x0 = max(y - 200, 0), max(x - 200, 0)
            lab, _ = nd.label(local[y0:y + 201, x0:x + 201] > max(15 * n, .006 * v))
            hard[y0:y + 201, x0:x + 201] |= nd.binary_dilation(lab == lab[y - y0, x - x0], iterations=3)
    return hard, len(ys)


def centre(L, n, radius):
    """Middle of the nebula: centroid of the extended light in a window that follows it."""
    H, W = L.shape
    small = nd.median_filter(g(L, 2)[::8, ::8], 11)
    yy, xx = np.mgrid[:small.shape[0], :small.shape[1]] * 8.
    cx, cy = W / 2, H / 2
    if radius < .35 * min(H, W):
        e = np.clip(small - np.percentile(small, 40) - 1.5 * n, 0, None)
        for _ in range(8):
            v = e * (np.hypot(xx - cx, yy - cy) < 1.3 * radius)
            if v.sum() <= 0:
                break
            cx, cy = (v * xx).sum() / v.sum(), (v * yy).sum() / v.sum()
        if np.hypot(cx - W / 2, cy - H / 2) > max(1.2 * radius, 400):
            cx, cy = W / 2, H / 2
    return cx, cy


def stars_layer(I, C, L, fill, hard, full, n, s, soft, top):
    """One colour per star, taken from its core, so there are no coloured edges."""
    fine = g(L, .5)
    star = np.clip(fine - fill(fine) - 1.2 * n, 0, None) * g(hard.astype("f4"), .8)
    sl = asinh(star, soft * n, top * n) * s["star_strength"]
    core = np.minimum(star, 40000) + 1e-3
    spread = g(core, 6) + 1e-3
    Q = np.stack(parallel(lambda i: g(np.clip(I[i] - C[i], 0, None) * core, 6) / spread, range(3), 3), -1)
    mean = Q[..., ::2].mean(-1)
    Q[..., 1] = np.clip(Q[..., 1], .92 * mean, 1.05 * mean)          # stars are never green or magenta
    white = g(nd.binary_dilation(full, iterations=2).astype("f4"), 3)[..., None]
    return tint(sl, 1 + (colour_ratio(Q, 2 * n, s["star_saturation"]) - 1) * (1 - white))


def render(t, s, log):
    I, lum, Ha, full, flats = pr.load(t)
    H, W = full.shape
    Y, X = np.ogrid[:H, :W]
    size = t.obj["size"] if t.obj else 12.
    R0 = min(size * 30 / (t.scale or 1.5), .33 * min(H, W))
    small = R0 < .2 * min(H, W)                            # a small object: the rest of the field is empty sky
    a = Ha if Ha is not None else I[1] if lum is None else lum
    cx, cy = centre(a - np.median(a), mad(a[::3, ::3]), R0)
    r = np.hypot(X - cx, Y - cy)
    R = R0 * s["size_factor"]
    skip = pr.binned((r < (R if small else 1.05 * R0)).astype("f4"), 32, 50) > .5
    order = (4 if flats == "none" else 2) if small else (3 if flats == "none" else 1)     # wide fields: a plane only
    log(f"   {'small' if small else 'large'} nebula at ({cx:.0f}, {cy:.0f}), radius {R0:.0f} px; flats: {flats}")
    fit = lambda c: c - pr.sky_fit(c, skip, order, percent=40 if small else 25)[0]
    planes = parallel(fit, [*I] + ([lum] if lum is not None else []))
    I, lum = np.stack(planes[:3]), planes[3] if lum is not None else None
    I, lum = pr.line_up(I, lum, log)
    pts = pr.field_stars(I, I[1] if lum is None else lum, full, r < R0)
    I, L, _, blur = pr.balance(t, I, lum, pts, log)
    e = np.array([mad((c - nd.median_filter(c, 3))[::3, ::3]) * 1.15 for c in I])         # pixel noise only
    if lum is None:
        w = e ** -2 / (e ** -2).sum()
        w = (.5 * w + .5 / 3).astype("f4")                 # keep enough red for the hydrogen
        L = np.tensordot(w, I, 1)
    n = float(mad((L - nd.median_filter(L, 3))[::3, ::3]) * 1.15)
    hard, count = star_mask(L, n, full, s["star_limit"] * 2.2)
    log(f"   {count} stars separated ({100 * hard.mean():.0f}% of the picture)")
    fill = filler(hard)
    C = np.stack(parallel(filler(nd.binary_dilation(hard, iterations=3)), [*I], 3))        # blue smears past the masks
    calm = (r > (1.3 * R if small else 1.1 * R0)) & ~hard

    if Ha is not None:
        obj = hydrogen(I, C, Ha - pr.sky_fit(Ha, skip, 1, percent=25 if not small else 40)[0],
                       hard, r, R0, small, calm, n, blur, s, log)
    else:
        obj = broadband(C, fill(L), hard, r, R0, small, calm, n, blur, s, log)
    out = 1 - (1 - obj) * (1 - stars_layer(I, C, L, fill, hard, full, n, s, s["star_soft"], 4000.))
    return out.astype("f4"), (cx, cy), calm, (r < .6 * R0) & ~hard


def curve(clean, n, sky, dark, ref, s):
    """Arcsinh curve through two points: the sky and the bright part of the nebula."""
    black, soft = dark - n, s["stretch_soft"] * n
    f = lambda v: np.arcsinh(np.clip(v - black, 0, None) / soft)
    top = f(ref) / s["object_level"]
    st, x0 = f(clean) / top, float(f(sky) / top)
    level, goal = s["object_level"], s["sky_brightness"]
    if x0 > goal:                                          # pull the sky down, keep the nebula point
        st = np.where(st < level, level * (st / level) ** (np.log(goal / level) / np.log(x0 / level)), st)
    return st


def contrast(st, m, s):
    for width, amount in ((5, s["contrast_small"]), (16, s["contrast_medium"]), (50, s["contrast_large"])):
        if amount:
            e = st - g(st, width)
            st = st + amount * m * np.where(e < 0, (.4 if width < 10 else .8) * e, e)
    st = np.clip(st, 0, None)
    return np.where(st > .7, .7 + .3 * np.tanh((st - .7) / .3), st).astype("f4")


def cleaned(S, calm, n, blur, hard, s, start=15, full_at=50):
    jobs = [S] + ([deconvolve(S, n, min(blur, 2.2), s["sharpen_steps"])] if s["sharpen_steps"] else [])
    clean, *sharp = parallel(lambda a: wavelet_clean(a, calm, s["noise"]), jobs, 2)
    sn = g(clean - np.median(clean[calm][::7]), 4) / n
    al = np.clip((sn - start) / (full_at - start), 0, 1) * (1 - g(hard.astype("f4"), 1.5))
    if sharp:
        clean = clean * (1 - al) + np.maximum(sharp[0], np.minimum(g(clean, 4) * .85, clean)) * al
    return clean + s["grain"] * .5 * (1 - al) * (S - clean), sn


def broadband(C, S, hard, r, R0, small, calm, n, blur, s, log):
    clean, sn = cleaned(S, calm, n, blur, hard, s, *((4, 16) if small else (15, 50)))
    sky = float(np.median(clean[calm][::7]))
    dark = float(np.percentile(g(clean, 6)[::4, ::4], .3))
    body = r < (.55 if small else .5) * R0
    ref = float(np.percentile(clean[body], 85))
    log(f"   nebula {(ref - sky) / n:.0f}x noise above the sky, darkest dust {(sky - dark) / n:.0f}x below")
    st = curve(clean, n, sky, dark, ref, s)
    st = contrast(st, np.clip(((g(clean, 10) - sky) / n - 1) / 15, 0, 1), s)
    hi, mid = np.clip((sn - 12) / 30, 0, 1), np.clip((sn - 3) / 10, 0, 1)
    A = np.stack(parallel(lambda c: g(c, 2) * hi + (1 - hi) * (g(c, 5) * mid + (1 - mid) * g(c, 16)), [*C], 3), -1)
    zero = np.array([np.median(g(c, 8)[calm][::7]) for c in C], "f4") - sky                # neutral sky
    A = np.maximum(A - zero - (dark - n), .1 * n)
    q = np.clip(colour_ratio(A, 2.2 * n, s["saturation"]), .3, 1.9)
    fade = np.clip((g(clean, 8) - sky) / n / 3, 0, 1)[..., None] if small else 1.
    return tint(st, 1 + (q - 1) * fade)


def hydrogen(I, C, Ha, hard, r, R0, small, calm, n, blur, s, log):
    nh = float(mad((Ha - nd.median_filter(Ha, 3))[::3, ::3]) * 1.15)
    own, _ = star_mask(Ha, nh, np.zeros(Ha.shape, bool), s["star_limit"] * 2.2)
    hh = own | nd.binary_erosion(hard, iterations=2)
    calm = calm & ~hh
    S = filler(hh)(Ha)
    middle = nd.median_filter(S, 7)                       # with few frames, specks survive the stacking: level them
    room = 2.2 * nh + .15 * np.clip(middle, 0, None)
    S = np.clip(S, middle - .7 * room, middle + room)
    clean, sn = cleaned(S, calm, nh, blur, hh, s, 4, 16)
    # the empty sky is the darkest part of a smooth map, not the middle: faint hydrogen covers most of the field
    wide = g(clean, 14)
    sky = float(np.percentile(wide[calm][::7], 45 if small else 12))
    clean = np.maximum(clean, np.minimum(wide, sky) - .4 * nh)          # no black holes between the clouds
    dark = sky - 1.2 * nh
    body = r < (.9 if small else .6) * R0
    ref = float(np.percentile(clean[body], 90 if small else 75))
    log(f"   hydrogen {(ref - sky) / nh:.0f}x noise above the sky")
    st = curve(clean, nh, sky, dark, ref, s)
    st = contrast(st, np.clip(((g(clean, 10) - sky) / nh - 1) / 8, 0, 1), s)
    grey = s["sky_brightness"]
    light = np.clip(st - grey, 0, None)[..., None]
    fade = np.clip(((g(clean, 14) - sky) / nh - .2) / .8, 0, 1)[..., None]
    col = np.array([s["ha_red"], s["ha_green"], s["ha_blue"]], "f4")
    obj = np.clip(np.minimum(st, grey)[..., None] + light * (.5 * (1 - fade) + col * fade), 0, 1)
    if small and s["teal"] > 0:                           # oxygen: what G and B show beyond hydrogen, if clearly there
        far = (r > 1.3 * R0) & (r < 2 * R0)
        both = g((C[1] + C[2]) / 2, 13)                   # one shared map: noise cannot become colour blotches
        nt = mad(both[far])
        bright = g((I[1] + I[2]) / 2, 3) > 25 * n         # the glow of bright stars is not oxygen
        glare = g(nd.binary_dilation(bright & hard, iterations=14).astype("f4"), 12)
        clear = np.clip(1 - 1.6 * glare, 0, 1)
        teal = np.clip(both - np.median(both[far]) - 1.5 * nt, 0, None)
        around = g(teal * clear, 22) / np.maximum(g(clear, 22), .05)
        teal = teal * clear + np.minimum(around, teal) * (1 - clear)       # close to bright stars: like the surroundings
        teal = teal * np.clip((1.3 * R0 + 60 - r) / 120, 0, 1) * np.clip((g(clean, 22) - sky) / nh / 2 - .5, 0, 1)
        sure = float(np.percentile(teal[r < .8 * R0], 85) / nt)
        log(f"   oxygen light: {sure:.1f}x noise, {'used' if sure > 1.5 else 'not used'}")
        if sure > 1.5:
            v = asinh(teal * s["teal"], 1.2 * n, 55 * n)[..., None] * np.array([.12, .85, .95], "f4")
            obj = 1 - (1 - obj) * (1 - np.clip(v, 0, 1))
    return obj
