"""Calibrate, debayer, align, match brightness, sigma-clipped weighted mean.

Every aligned frame goes to a temporary file and the frames are averaged strip by strip, so memory use stays
small however many frames there are."""
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np
from astropy.io import fits
from scipy import ndimage as nd

from . import calibration
from .calibration import CFA, load
from .frames import NARROW, mad

DEBAYER_WB = (1.6, 1.3)                                   # rough red, blue gain while debayering
CLOUDS = 2.2                                              # frames this much fainter than the typical one are left out


@nb.njit(cache=True, fastmath=True)
def debayer(m, k, out):
    """Malvar-He-Cutler demosaic (RGGB), colour k (0 R, 1 G, 2 B)."""
    H, W = m.shape
    for y in range(H):
        for x in range(W):
            yy, xx = y, x
            if y < 2 or x < 2 or y >= H - 2 or x >= W - 2:      # border: nearest inner pixel of the same colour
                yy, xx = min(max(y, 2), H - 3), min(max(x, 2), W - 3)
                yy += ((yy - y) & 1) if yy < H // 2 else -((yy - y) & 1)
                xx += ((xx - x) & 1) if xx < W // 2 else -((xx - x) & 1)
            c = m[yy, xx]
            red, blue = (yy & 1 == 0) and (xx & 1 == 0), (yy & 1 == 1) and (xx & 1 == 1)
            n1, e1 = m[yy - 1, xx] + m[yy + 1, xx], m[yy, xx - 1] + m[yy, xx + 1]
            n2, e2 = m[yy - 2, xx] + m[yy + 2, xx], m[yy, xx - 2] + m[yy, xx + 2]
            d = m[yy - 1, xx - 1] + m[yy - 1, xx + 1] + m[yy + 1, xx - 1] + m[yy + 1, xx + 1]
            if k == 1:
                v = (4 * c + 2 * (n1 + e1) - n2 - e2) / 8 if (red or blue) else c
            elif (k == 0 and red) or (k == 2 and blue):
                v = c
            elif red or blue:
                v = (6 * c + 2 * d - 1.5 * (n2 + e2)) / 8
            elif (yy & 1 == 0) == (k == 0):               # the wanted colour is left and right
                v = (5 * c + 4 * e1 - d - e2 + .5 * n2) / 8
            else:
                v = (5 * c + 4 * n1 - d - n2 + .5 * e2) / 8
            out[y, x] = v


@nb.njit(cache=True)
def _lonely(c, n, out):
    H, W = c.shape
    for y in range(H):
        for x in range(W):
            v = c[y, x]
            if v > 8 * n:
                top = -1e9
                for a in range(max(y - 1, 0), min(y + 2, H)):
                    for b in range(max(x - 1, 0), min(x + 2, W)):
                        if (a != y or b != x) and c[a, b] > top:
                            top = c[a, b]
                out[y, x] = top < .15 * v + 2.5 * n


def spikes(m, osc):
    """Isolated single pixels (hot pixels, cosmic rays); real stars light up their neighbours too."""
    out = np.zeros(m.shape, bool)
    for sl in ([(slice(y, None, 2), slice(x, None, 2)) for y, x in CFA] if osc else [(slice(None), slice(None))]):
        c = m[sl]
        s = nd.median_filter(c[::16, ::16], 9)
        c = np.ascontiguousarray(c - nd.zoom(s, (c.shape[0] / s.shape[0], c.shape[1] / s.shape[1]), order=1))
        o = np.zeros(c.shape, bool)
        _lonely(c.astype("f4"), float(mad(c[::3, ::3])), o)
        out[sl] = o
    return out


def star_flux(im, pts, r=7):
    return np.array([im[y - r:y + r + 1, x - r:x + r + 1].sum()
                     - (2 * r + 1) ** 2 * np.median(im[y - 2 * r:y + 2 * r + 1, x - 2 * r:x + 2 * r + 1])
                     for x, y in pts])


def repair(m, bad, step):
    """Replace bad pixels by the median of their good neighbours of the same colour."""
    H, W = m.shape
    ys, xs = np.where(bad)
    m[ys, xs] = np.nan
    v = []
    for a in (-step, 0, step):
        for b in (-step, 0, step):
            if a or b:
                y, x = ys + a, xs + b
                v.append(np.where((y >= 0) & (y < H) & (x >= 0) & (x < W), m[np.clip(y, 0, H - 1), np.clip(x, 0, W - 1)], np.nan))
    m[ys, xs] = np.nan_to_num(np.nanmedian(v, 0))


def register(args):
    """One raw frame -> aligned planes on disk. Returns star brightness and noise per plane."""
    i, r, work, flat_name, pts = args
    np.seterr(all="ignore")
    import warnings
    warnings.filterwarnings("ignore")
    m = load(r["path"])
    H, W = m.shape
    osc = r["osc"]
    sat = nd.binary_dilation(m > 60000, iterations=3).astype("f4")
    m -= np.load(work + "/base.npy", mmap_mode="r")
    if flat_name:
        m /= np.load(f"{work}/{flat_name}.npy", mmap_mode="r")
    repair(m, np.load(work + "/bad.npy", mmap_mode="r") | spikes(m, osc), 2 if osc else 1)
    inv = np.linalg.inv(np.c_[r["M"], [0, 0, 1]])
    A = np.array([[inv[1, 1], inv[0, 1]], [inv[1, 0], inv[0, 0]]])
    o = np.array([inv[2, 1], inv[2, 0]])
    cut = nd.affine_transform(sat, A, o, order=1, cval=0) > .2
    yy, xx = np.ogrid[:H, :W]
    sy, sx = A[0, 0] * yy + A[0, 1] * xx + o[0], A[1, 0] * yy + A[1, 1] * xx + o[1]
    outside = ~((sy > 3) & (sy < H - 4) & (sx > 3) & (sx < W - 4))
    del sy, sx, sat
    planes = [3] if osc and r["ch"] == "Ha" else [0, 1, 2] if osc else [None]
    if osc and r["ch"] != "Ha":
        m[0::2, 0::2] *= DEBAYER_WB[0]
        m[1::2, 1::2] *= DEBAYER_WB[1]
    flux, noise = [], []
    store = np.lib.format.open_memmap(f"{work}/reg{i:04d}.npy", "w+", "f2", (len(planes), H, W))
    for j, k in enumerate(planes):
        if k == 3:                                        # Ha through a colour camera: red pixels only
            red = m[0::2, 0::2]
            warp = lambda im, order: nd.affine_transform(im, A / 2, o / 2, output_shape=(H, W), order=order, mode="nearest")
            # stay within the neighbouring pixels: no dark rings around sharp stars
            w = np.clip(warp(red, 3), warp(nd.minimum_filter(red, 3), 1), warp(nd.maximum_filter(red, 3), 1)).astype("f4")
        else:
            p = m
            if k is not None:
                p = np.empty((H, W), "f4")
                debayer(m, k, p)
            w = nd.affine_transform(p, A, o, order=3, mode="nearest", output="f4")
        inside = w[::5, ::5][~outside[::5, ::5]]
        w -= np.median(inside)
        flux.append(star_flux(w, pts))
        noise.append(float(mad(inside)))
        w /= 4                                            # keeps bright stars inside the 16-bit float range
        w[outside] = np.nan
        store[j] = w
    store.flush()
    del store
    np.save(f"{work}/cut{i:04d}.npy", np.packbits(cut, axis=1))
    return np.array(flux), np.array(noise)


@nb.njit(parallel=True, cache=True)
def merge(C, cut, sd, w0, gain, clip, out, cover, allcut):
    """Weighted mean of the values that agree with the median; overexposed values only where nothing else exists."""
    n, h, X = C.shape
    for y in nb.prange(h):
        v = np.empty(n, np.float32)
        who = np.empty(n, np.int64)
        for x in range(X):
            fine = good = 0
            for i in range(n):
                if np.isfinite(C[i, y, x]):
                    fine += 1
                    if not cut[i, y, x]:
                        good += 1
            cover[y, x] = fine / n
            allcut[y, x] = fine > 0 and good == 0
            k = 0
            for i in range(n):
                if np.isfinite(C[i, y, x]) and (good == 0 or not cut[i, y, x]):
                    v[k] = C[i, y, x]
                    who[k] = i
                    k += 1
            if k == 0:
                out[y, x] = 0
                continue
            if k == 1:
                out[y, x] = v[0]
                continue
            mid = np.median(v[:k]) if k > 2 else min(v[0], v[1])      # two frames: trust the lower one on conflict
            p = max(mid, 0.)
            t = w = 0.
            for j in range(k):
                i = who[j]
                s = sd[i] ** 2 + (.13 * p) ** 2 + p * gain[i]         # sky noise, seeing changes, photon noise
                if k == 2:
                    s *= 2
                if (v[j] - mid) ** 2 < clip * clip * s:
                    t += v[j] * w0[i]
                    w += w0[i]
            out[y, x] = t / w if w > 0 else mid


def free_memory():
    """Free memory in GB (Windows); other systems: assume 8."""
    try:
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (x, ctypes.c_ulonglong) for x in ("total", "free", "a", "b", "c", "d", "e")]
        m = M()
        m.len = ctypes.sizeof(M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.free / 2 ** 30
    except Exception:
        return 8.


def adu_step(path):
    """Cameras with less than 16 bits store multiples of 4 or 16; needed to know the photon noise."""
    v = np.unique(fits.getdata(path)[::16, ::16].astype("i4"))
    return max(int(np.gcd.reduce(np.diff(v))), 1) if len(v) > 2 else 1


def run(t, frames, ref, s, log):
    log("2. Checking calibration files")
    used = [r for r in frames if not r["bad"]]
    if used[0]["osc"] and used[0]["bayer"] != "RGGB":
        raise SystemExit(f"Bayer pattern {used[0]['bayer']} is not supported yet (only RGGB).")
    H, W = used[0]["size"]
    work = t.out + "/work"
    shutil.rmtree(work, ignore_errors=True)               # only ever holds this stage's own temporary files
    os.makedirs(work)
    need = sum((3 if r["ch"] == "RGB" else 1) for r in used) * H * W * 2 / 2 ** 30
    if shutil.disk_usage(work).free / 2 ** 30 < need + 3:
        raise SystemExit(f"Not enough disk space: {need:.0f} GB are needed for temporary files.")
    try:
        _run(t, used, ref, s, log, work, H, W, need)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run(t, used, ref, s, log, work, H, W, need):
    base, flats, bad, kind = calibration.masters(t.cal, used, log)
    np.save(work + "/base.npy", base)
    np.save(work + "/bad.npy", bad)
    for c, f in flats.items():
        np.save(f"{work}/flat_{c}.npy", f)
    names = {c: f"flat_{c}" for c in flats}
    del base, flats, bad
    for limit in (15000, 45000):                          # stars to compare the brightness of the frames with
        pts = [(int(round(x)), int(round(y))) for x, y, p in ref["stars"] if p < limit
               and 60 < x < W - 60 and 60 < y < H - 60][:150]
        if len(pts) >= 20:
            break
    if len(pts) < 5:
        raise SystemExit(f"Only {len(pts)} usable stars in the best frame ({ref['name']}): the frames cannot be compared.")
    workers = int(np.clip(free_memory() * .7 / (H * W * 60 / 2 ** 30), 1, 4))
    log(f"3. Calibrating and aligning {len(used)} frames ({workers} at a time, {need:.1f} GB of temporary files)")
    start, info = time.time(), []
    with ProcessPoolExecutor(workers) as ex:
        for x in ex.map(register, [(i, r, work, names.get(r["ch"]), pts) for i, r in enumerate(used)]):
            info.append(x)
            k = len(info)
            if k % max(1, len(used) // 10) == 0 or k == len(used):
                left = (time.time() - start) / k * (len(used) - k)
                log(f"   {k} of {len(used)}" + (f", about {left / 60:.1f} min left" if left > 20 else ""))

    log("4. Stacking")
    variance = adu_step(used[0]["path"]) / max(used[0]["egain"], .05)
    start = time.time()

    def combine(kind_of, cuts_of):
        res, count, scales = {}, {}, {}
        for ch in ("L", "R", "G", "B", "Ha", "OIII", "SII", "RGB"):
            for short in (False, True):
                ids = [i for i, r in enumerate(used) if r["ch"] == ch and r["short"] == short]
                for j, c in enumerate(("R", "G", "B") if ch == "RGB" else (ch,)):
                    if not ids:
                        continue
                    F = np.array([info[i][0][j] for i in ids])
                    typical = np.median(F, 0)
                    q = np.array([np.median((typical / f)[(typical > 0) & (f > 0)]) for f in F])
                    q = np.where(np.isfinite(q), q, np.nanmedian(q) if np.isfinite(q).any() else 1.)
                    longest = max(used[i]["exp"] for i in ids)
                    keep = q < CLOUDS * np.median(q) * np.array([longest / used[i]["exp"] for i in ids])
                    if not keep.all():
                        log(f"   {c}: {int((~keep).sum())} frames left out because of clouds")
                    q, use = q[keep], [i for i, k in zip(ids, keep) if k]
                    sd = np.array([info[i][1][j] for i in use]) * q
                    w0 = np.array([used[i]["major"] / max(used[i]["ratio"], .2) ** .5 for i in use]) ** -2. / sd ** 2
                    g = q * variance * (DEBAYER_WB[0] if ch == "RGB" and c == "R" else DEBAYER_WB[1] if ch == "RGB" and c == "B" else 1)
                    regs = [np.load(f"{work}/{kind_of}{i:04d}.npy", mmap_mode="r") for i in use]
                    cuts = [np.load(f"{work}/{cuts_of}{i:04d}.npy") for i in use]
                    out, cover, allcut = np.empty((H, W), "f4"), np.empty((H, W), "f4"), np.empty((H, W), bool)
                    step = max(32, int(.35 * 2 ** 30 / (len(use) * W * 5)))
                    for y in range(0, H, step):
                        C = np.stack([np.asarray(r[j, y:y + step], "f4") * np.float32(4 * a) for r, a in zip(regs, q)])
                        cut = np.stack([np.unpackbits(k[y:y + step], axis=1, count=W).astype(bool) for k in cuts])
                        merge(C, cut, sd, w0, g, s["clip_sigma"], out[y:y + step], cover[y:y + step], allcut[y:y + step])
                    del regs
                    name = c + ("_short" if short else "")
                    res[name], count[name], scales[name] = (out, cover, allcut), use, dict(zip(use, q))
                    log(f"   {name}: {len(use)} frames, {sum(used[i]['exp'] for i in use) / 60:.0f} min, "
                        f"noise {mad((out - nd.median_filter(out, 3))[200:-200:3, 200:-200:3]):.1f}")
        return res, count, scales

    stars = {}
    if t.kind == "comet":
        from . import comet
        shift, place, path = comet.track(used, work, t.scale, log)
        for i in range(len(used)):
            comet.even_sky(work, i, path[i])
        log("   finding the stars:")
        first, _, _ = combine("reg", "cut")
        comet.follow(used, work, shift, path, {c: comet.star_places(v[0]) for c, v in first.items()}, W)
        del first
        log("   following the comet:")
        res, count, scales = combine("com", "comcut")
        for c, (picture, _, _) in res.items():
            for i in count[c]:
                plane = "RGB".index(c[0]) if used[i]["ch"] == "RGB" else 0
                comet.take_out(work, i, plane, shift[i], picture, scales[c][i])
        log("   following the stars, comet taken out:")
        stars, _, _ = combine("reg", "cut")
    else:
        res, count, _ = combine("reg", "cut")

    # overexposed star centres come from the short frames
    full = np.zeros((H, W), bool)
    wide = [c for c in res if not c.endswith("_short") and c not in NARROW]
    for c in wide or [c for c in res if not c.endswith("_short")]:
        sat = res[c][2]
        if c + "_short" in res:
            a, b = star_flux(res[c][0], pts), star_flux(res[c + "_short"][0], pts)
            ok = (a > 0) & (b > 0)
            m = np.clip(nd.gaussian_filter(nd.binary_dilation(sat, iterations=2).astype("f4"), 1.5) * 1.5, 0, 1)
            res[c] = (res[c][0] * (1 - m) + res[c + "_short"][0] * float(np.median((a / b)[ok])) * m, res[c][1], sat)
            sat = res[c + "_short"][2]
        full |= sat
    # keep the part that nearly all frames cover, or most of them if the pointing changed a lot
    cover = np.minimum.reduce([v[1] for v in res.values()])
    for least in (.9, .6):
        ys, xs = np.where((cover >= least).mean(1) > .9)[0], np.where((cover >= least).mean(0) > .9)[0]
        if len(ys) and len(xs) and (ys[-1] - ys[0]) * (xs[-1] - xs[0]) > .85 * H * W:
            break
    sl = (slice(ys[0] + 6, ys[-1] - 6), slice(xs[0] + 6, xs[-1] - 6))
    d = t.out + "/stacks"
    os.makedirs(d, exist_ok=True)
    for old in ("L", "R", "G", "B", "Ha", "OIII", "SII"):                # stacks of an earlier run with other filters
        if old not in res and os.path.exists(f"{d}/{old}.fit"):
            os.remove(f"{d}/{old}.fit")
    h0 = fits.getheader(ref["path"])
    for c in [c for c in res if not c.endswith("_short")]:
        h = fits.Header()
        for k in ("OBJECT", "INSTRUME", "TELESCOP", "FOCALLEN", "XPIXSZ", "GAIN", "OFFSET", "RA", "DEC"):
            if h0.get(k) is not None:
                h[k] = h0[k]
        h["FILTER"], h["NCOMBINE"] = c, len(count[c])
        h["EXPTIME"] = (sum(used[i]["exp"] for i in count[c]), "total integration (s)")
        h.add_history("Calibrated, star-aligned, sigma-clipped weighted mean; gradient NOT removed")
        fits.PrimaryHDU(res[c][0][sl].astype("f4"), h).writeto(f"{d}/{c}.fit", overwrite=True)
    for c in [c for c in stars if not c.endswith("_short")]:
        fits.PrimaryHDU(stars[c][0][sl].astype("f4")).writeto(f"{d}/stars_{c}.fit", overwrite=True)
    with open(d + "/info.json", "w") as f:
        json.dump(dict(flats=kind != "none", flat_kind=kind, mono=not used[0]["osc"],
                       **(dict(comet=[float(place[0] - sl[1].start), float(place[1] - sl[0].start)]) if stars else {})), f)
    fits.PrimaryHDU(full[sl].astype("u1")).writeto(d + "/overexposed.fit", overwrite=True)
    log(f"   picture {sl[1].stop - sl[1].start} x {sl[0].stop - sl[0].start}, stacked in {(time.time() - start) / 60:.1f} min")
