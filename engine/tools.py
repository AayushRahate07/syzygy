"""Image tools shared by all renderers."""
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
from scipy import ndimage as nd

from .frames import mad

NOISE_K = [4.5, 4.2, 3.8, 3.4, 2.8, 2.2]          # noise threshold per detail size


def g(a, k):
    """Gaussian blur; wide ones are worked out on a 4x smaller picture, which looks the same and is much faster."""
    if k < 12 or min(a.shape) < 400:
        return nd.gaussian_filter(a, k, truncate=3.)
    H, W = a.shape
    p = np.pad(a, ((0, -H % 4), (0, -W % 4)), mode="edge")
    s = p.reshape(p.shape[0] // 4, 4, p.shape[1] // 4, 4).mean((1, 3), dtype="f4")
    s = nd.gaussian_filter(s, np.sqrt(k * k - 3.9) / 4, truncate=3.)
    return _up4(s, H, W)


@nb.njit(cache=True, nogil=True, fastmath=True)
def _up4(s, H, W):
    h, w = s.shape
    out = np.empty((H, W), np.float32)
    for y in range(H):
        a = (y + .5) / 4 - .5
        i = min(max(int(np.floor(a)), 0), h - 2)
        a = min(max(a - i, 0.), 1.)
        for x in range(W):
            b = (x + .5) / 4 - .5
            j = min(max(int(np.floor(b)), 0), w - 2)
            b = min(max(b - j, 0.), 1.)
            out[y, x] = (1 - a) * ((1 - b) * s[i, j] + b * s[i, j + 1]) + a * ((1 - b) * s[i + 1, j] + b * s[i + 1, j + 1])
    return out


@nb.njit(cache=True, nogil=True, fastmath=True)
def _spline(a, s):
    """B3-spline smoothing with holes of size s (one level of the starlet transform)."""
    H, W = a.shape
    t, out = np.empty((H, W), np.float32), np.empty((H, W), np.float32)
    m = lambda i, n: -i - 1 if i < 0 else (2 * n - 1 - i if i >= n else i)
    for y in range(H):
        p, q, u, v = m(y - 2 * s, H), m(y - s, H), m(y + s, H), m(y + 2 * s, H)
        for x in range(W):
            t[y, x] = (a[p, x] + a[v, x] + 4 * (a[q, x] + a[u, x]) + 6 * a[y, x]) / 16
    for y in range(H):
        for x in range(W):
            if 2 * s <= x < W - 2 * s:
                p, q, u, v = x - 2 * s, x - s, x + s, x + 2 * s
            else:
                p, q, u, v = m(x - 2 * s, W), m(x - s, W), m(x + s, W), m(x + 2 * s, W)
            out[y, x] = (t[y, p] + t[y, v] + 4 * (t[y, q] + t[y, u]) + 6 * t[y, x]) / 16
    return out


def parallel(f, items, n=4):
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(f, items))


def remove_gradient(a, order, skip):
    """Subtract a smooth polynomial sky; `skip` marks the object (binned 16x)."""
    b = 16
    H, W = a.shape
    hh, ww = H // b, W // b
    B = np.percentile(a[:hh * b, :ww * b].reshape(hh, b, ww, b).transpose(0, 2, 1, 3).reshape(hh, ww, -1), 40, -1)
    yy, xx = np.mgrid[:hh, :ww]
    P = np.stack([(xx / ww * 2 - 1) ** i * (yy / hh * 2 - 1) ** j
                  for i in range(order + 1) for j in range(order + 1 - i)], -1)
    ok = ~skip
    for _ in range(6):
        k = np.linalg.lstsq(P[ok], B[ok], rcond=None)[0]
        r = B - P @ k
        ok = ~skip & (r < 1.8 * mad(r[ok])) & (r > -3 * mad(r[ok]))
    c = np.meshgrid((np.arange(H) + .5) / b - .5, (np.arange(W) + .5) / b - .5, indexing="ij")
    return a - nd.map_coordinates((P @ k).astype("f4"), c, order=1, mode="nearest")


def asinh(x, soft, top):
    return np.arcsinh(x / soft) / np.arcsinh(top / soft)


def refine_channels(I, pts):
    """Shift R, G, B onto L with sub-pixel star centroids."""
    Y, X = np.mgrid[-9:10, -9:10]

    def centroid(c):
        dx = dy = 0.
        for _ in range(12):
            w = np.exp(-((X - dx) ** 2 + (Y - dy) ** 2) / 18.) * np.clip(c, 0, None)
            t = w.sum()
            dx += 1.6 * ((w * X).sum() / t - dx)
            dy += 1.6 * ((w * Y).sum() / t - dy)
        return dx, dy

    pos, off = [], []
    for x, y in pts[:110]:
        c = [centroid(I[k][y - 9:y + 10, x - 9:x + 10]) for k in range(4)]
        off.append(np.array(c) - c[0])
        pos.append((x, y))
    pos, off = np.array(pos, float), np.array(off)
    c = np.array([I.shape[2], I.shape[1]]) / 2
    u = (pos - c) / 1500
    for k in (1, 2, 3):
        d = off[:, k]
        ok = np.hypot(*(d - np.median(d, 0)).T) < 1.2
        M = np.linalg.lstsq(np.c_[np.ones(ok.sum()), u[ok]], d[ok], rcond=None)[0]
        mat = np.array([[1 + M[2, 1] / 1500, M[1, 1] / 1500],
                        [M[2, 0] / 1500, 1 + M[1, 0] / 1500]])
        o = [M[0, 1] - (M[2, 1] * c[1] + M[1, 1] * c[0]) / 1500,
             M[0, 0] - (M[2, 0] * c[1] + M[1, 0] * c[0]) / 1500]
        I[k] = nd.affine_transform(I[k], mat, o, order=3, mode="nearest")
    return I


def wavelet_clean(a, sky, strength):
    """Starlet (a trous B3-spline) noise reduction."""
    c, out = np.ascontiguousarray(a, dtype="f4"), 0
    for j in range(6):
        s = _spline(c, 2 ** j)
        d = c - s
        th = NOISE_K[j] * strength * mad(d[::2, ::2][sky[::2, ::2]])
        e = g(abs(d), 2 ** j * 1.2) * 1.25                # keep areas with real structure
        q = np.clip((np.maximum(abs(d), e) - .55 * th) / (.6 * th), 0, 1)
        out = out + d * g(q.astype("f4"), 1 + j * .7)
        c = s
    return out + c


def deconvolve(a, n, sigma, steps):
    """Richardson-Lucy sharpening: undoes part of the blur measured from the stars."""
    p = 4 * n
    d = np.maximum(a + p, .1 * n)
    x = g(d, 1)
    for _ in range(steps):
        x = x * g(d / np.maximum(g(x, sigma), .1 * n), sigma)
    return x - p


def colour_ratio(A, base, sat):
    q = (A + base) / (A.mean(-1, keepdims=True) + base)
    q = np.clip(1 + (q - 1) * sat, .15, 2.4)
    return q / (q @ np.array([.3, .59, .11], "f4"))[..., None]


def tint(l, q):
    """Apply colour to a brightness image without clipping."""
    l = np.clip(l, 0, 1)[..., None]
    o = l * q
    mx = np.maximum(o.max(-1, keepdims=True), 1e-6)
    return np.clip(l + (o - l) * np.where(mx > 1, np.clip((1 - l) / np.maximum(mx - l, 1e-6), 0, 1), 1), 0, 1)


def filler(hard):
    """Returns a function that replaces masked stars by their smooth surroundings."""
    clear = (~hard).astype("f4")
    sizes = (4, 9, 20, 45)
    dens = parallel(lambda k: g(clear, k), sizes)

    def fill(a):
        o = ok = None
        for k, d in zip(sizes, dens):
            v = g(a * clear, k) / np.maximum(d, 1e-6)
            o = v if o is None else np.where(ok, o, v)
            ok = d > .12 if ok is None else ok | (d > .12)
        return np.where(hard, g(o, 1.5), a)
    return fill


def star_width(L, pts):
    """Typical star blur (sigma, pixels) from the area above half brightness."""
    v = []
    for x, y in pts[:80]:
        c = L[y - 12:y + 13, x - 12:x + 13]
        c = c - np.median(np.r_[c[0], c[-1], c[:, 0], c[:, -1]])
        v.append(2 * np.sqrt((c > c[11:14, 11:14].max() / 2).sum() / np.pi) / 2.355)
    return float(np.clip(np.median(v), .8, 4)) if v else 2.
