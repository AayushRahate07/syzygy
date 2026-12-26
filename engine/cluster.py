"""Star clusters. Every star is signal here, so nothing is masked, removed or refilled: the colours are
aligned, all stars get the same round shape in every colour, then one stretch for the whole picture."""
import numpy as np
from scipy import fft
from scipy import ndimage as nd

from .frames import mad
from .stack import star_flux
from .tools import asinh, colour_ratio, g, parallel, tint

WIDTH = 1.17                                              # star width after reshaping, x the measured width


def tile_shift(a, b):
    """Shift (y, x) of picture tile a against b, from their cross-correlation."""
    k = len(a) // 2
    win = np.outer(np.hanning(2 * k), np.hanning(2 * k))
    f = lambda z: fft.rfft2(np.arcsinh((g(z, .8) - g(z, 6)) / (3 * mad(z) + 1e-6)) * win)
    c = np.fft.fftshift(fft.irfft2(f(a) * np.conj(f(b)), s=a.shape))
    q = c[k - 4:k + 5, k - 4:k + 5]
    y, x = np.unravel_index(q.argmax(), q.shape)
    if not (0 < y < 8 and 0 < x < 8):
        return None
    top = lambda m, z, p: (m - p) / 2 / (m - 2 * z + p)
    return y - 4 + top(q[y - 1, x], q[y, x], q[y + 1, x]), x - 4 + top(q[y, x - 1], q[y, x], q[y, x + 1])


def align_colours(I, ref, half=200):
    """Move every colour onto I[ref]; the shift may change smoothly over the picture."""
    H, W = I[ref].shape
    at = [(y, x) for y in np.linspace(half, H - half, 7).astype(int) for x in np.linspace(half, W - half, 7).astype(int)]
    grid = np.meshgrid(np.arange(H, dtype="f4"), np.arange(W, dtype="f4"), indexing="ij")
    basis = lambda y, x: [np.ones_like(y), y, x, y * y, x * y, x * x]
    u, v = grid[0] / H * 2 - 1, grid[1] / W * 2 - 1

    def move(c):
        s = parallel(lambda q: tile_shift(*(z[q[0] - half:q[0] + half, q[1] - half:q[1] + half] for z in (c, I[ref]))), at)
        ok = np.array([z is not None for z in s])
        d = np.array([z for z in s if z is not None])
        if len(d) < 15:                                   # too few stars to measure it: leave the colour alone
            return c, 0.
        P = np.stack(basis(*(np.array(at)[ok].T / np.array([[H], [W]]) * 2 - 1)), -1)
        use = np.ones(len(d), bool)
        for _ in range(4):
            k = np.linalg.lstsq(P[use], d[use], rcond=None)[0]
            e = np.hypot(*(d - P @ k).T)
            use = e < max(.15, 2.5 * np.median(e))
        w = [sum(a * z for a, z in zip(k[:, i], basis(u, v))) for i in (0, 1)]
        return nd.map_coordinates(c, [grid[0] + w[0], grid[1] + w[1]], order=3, mode="nearest").astype("f4"), float(np.median(np.hypot(*d.T)))
    done = [(c, 0.) if k == ref else move(c) for k, c in enumerate(I)]
    return np.stack([c for c, _ in done]), [d for _, d in done]


def star_shapes(I, ref, pts, k=16):
    """Average star of each colour, centred on I[ref]."""
    Y, X = np.mgrid[-k:k + 1, -k:k + 1]
    ring, out = np.hypot(Y, X) > .8 * k, []
    for x, y in pts:
        c = I[:, y - k:y + k + 1, x - k:x + k + 1]
        if c.shape[1:] != Y.shape:
            continue
        c = c - np.median(c[:, ring], 1)[:, None, None]
        w = np.clip(c[ref], 0, None) * np.exp(-(Y ** 2 + X ** 2) / 18.)
        o = (w * Y).sum() / w.sum(), (w * X).sum() / w.sum()
        c = np.stack([nd.shift(z, (-o[0], -o[1]), order=1) for z in c])
        out.append(c / c[:, abs(Y[:, 0]) < 5][:, :, abs(X[0]) < 5].sum((1, 2))[:, None, None])
    p = np.median(out, 0) * np.clip((.95 * k - np.hypot(Y, X)) / (.3 * k), 0, 1)
    return np.clip(p, 0, None) / np.clip(p, 0, None).sum((1, 2))[:, None, None]


def reshape_stars(I, shapes, width, eps):
    """Give all colours the same round star: no coloured edges."""
    pad = 32
    H, W = I[0].shape
    s = [fft.next_fast_len(n + 2 * pad, real=True) for n in (H, W)]
    fy, fx = fft.fftfreq(s[0])[:, None], fft.rfftfreq(s[1])[None]
    goal = np.exp(-2 * (np.pi * width) ** 2 * (fy ** 2 + fx ** 2)).astype("f4")
    out = []
    for c, p in zip(I, shapes):
        z = np.zeros(s, "f4")
        k = len(p) // 2
        z[:2 * k + 1, :2 * k + 1] = p
        P = fft.rfft2(np.roll(z, (-k, -k), (0, 1)), workers=4)
        a = np.pad(c, ((pad, s[0] - H - pad), (pad, s[1] - W - pad)), mode="reflect")
        F = fft.rfft2(a, workers=4) * goal * np.conj(P) / (abs(P) ** 2 + eps) * (1 + eps)
        out.append(fft.irfft2(F, s=s, workers=4)[pad:pad + H, pad:pad + W].astype("f4"))
    return np.stack(out)


def render(t, s, log):
    from . import prepare as pr
    I, lum, _, full, flats = pr.load(t)
    H, W = full.shape
    Y, X = np.ogrid[:H, :W]
    R0 = min((t.obj["size"] if t.obj else 12.) * 30 / (t.scale or 1.5), .33 * min(H, W))
    centre = (W / 2, H / 2)
    a = nd.median_filter(g(I[1], 2)[::8, ::8], 9)         # the crowded middle is the brightest smooth part
    m = np.hypot(X[:, ::8] - W / 2, Y[::8] - H / 2) < .3 * min(H, W)
    m = m[:a.shape[0], :a.shape[1]]
    e = np.clip(a - np.median(a[~m]) - 4 * mad(a[~m]), 0, None) * m
    if e.sum() > 0:
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]] * 8.
        centre = (float((e * xx).sum() / e.sum()), float((e * yy).sum() / e.sum()))
    r = np.hypot(X - centre[0], Y - centre[1])
    far = r > min(1.5 * R0, .45 * min(H, W))
    skip = pr.binned((~far).astype("f4"), 32, 50) > .5
    order = 4 if flats == "none" else 2
    planes = parallel(lambda c: c - pr.sky_fit(c, skip, order)[0], [*I] + ([lum] if lum is not None else []))
    I, lum = np.stack(planes[:3]), planes[3] if lum is not None else None
    I, lum = pr.line_up(I, lum, log)
    pts = pr.field_stars(I, I[1] if lum is None else lum, full, ~far)
    if len(pts) < 40:
        pts = pr.field_stars(I, I[1] if lum is None else lum, full)
    I, L, _, blur = pr.balance(t, I, lum, pts, log)
    I = np.stack([I[0] * s["warmth"], I[1], I[2] / s["warmth"]])
    I = np.stack([c - np.percentile(c[far][::5], 40) for c in I])
    L = L - np.percentile(L[far][::5], 40)
    n = float(np.percentile(L[far][::5], 40) - np.percentile(L[far][::5], 10)) / 1.03      # the half without stars

    # in the crowded middle all colours get the same star shape, so neighbours keep their own colour
    p = g(I[1], 1.5)
    ys, xs = np.where((p == nd.maximum_filter(p, 25)) & (p > 60 * mad(I[1][::3, ::3])) & (I.max(0) < 40000)
                      & (r > .45 * R0) & (r < 1.6 * R0) & ~nd.binary_dilation(full, iterations=20))
    ok = (np.minimum(xs, ys) > 30) & (xs < W - 30) & (ys < H - 30)
    near = [(int(x), int(y)) for x, y in zip(xs[ok], ys[ok])]
    A = reshape_stars(I, star_shapes(I, 1, near), WIDTH * blur, .002) if len(near) >= 25 else np.stack([g(c, 1.) for c in I])
    planes = I
    soft = g(L, .8 * blur)

    # brightness: smoothed where faint, untouched where bright (no sharpening: it puts rings around stars)
    sn = soft / n
    hi = np.clip((sn - 6) / 25, 0, 1)
    x = np.clip(np.maximum(soft, 0) * (1 - hi) + L * hi - 1.5 * s["noise"] * n, 0, None)
    top = max(float(np.percentile(x[r < .25 * R0], 99.9)), 20 * n)
    st = asinh(x, s["star_soft"] * n, top) * s["star_strength"]
    st = np.where(st > .75, .75 + .25 * np.tanh((st - .75) / .25), st)

    # one even colour per star; in the crowded middle the reshaped stars keep neighbours apart
    even = np.stack(parallel(lambda c: g(np.clip(c, 0, None), 2 * blur), planes[:3], 3))
    k = np.clip((r / R0 - .4) / .3, 0, 1)
    k = np.maximum(k, np.clip(1.5 * g(nd.binary_dilation(sn > 900, iterations=int(3 * blur)).astype("f4"), 3), 0, 1))
    colour = np.clip(A[:3], 0, None) * (1 - k) + even * k
    q = np.clip(colour_ratio(colour.transpose(1, 2, 0), 2 * n, s["saturation"]), .6, 1.5)
    white = g(nd.binary_dilation(full, iterations=3).astype("f4"), 3)
    fade = np.clip((sn - 3) / 12, 0, 1) * (1 - white)
    sky = s["sky_brightness"]
    out = tint(sky + (1 - sky) * st, 1 + (q - 1) * fade[..., None]).astype("f4")

    return out, centre, far & (sn < 3), r < .1 * R0
