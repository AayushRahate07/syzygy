"""Test calibration files before using them, then build the masters."""
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits
from scipy import ndimage as nd

from .frames import USED, mad

SAME = np.zeros((5, 5), bool)
SAME[::2, ::2] = True
CFA = [(0, 0), (0, 1), (1, 0), (1, 1)]


def load(p):
    return fits.getdata(p).astype("f4")


def blocks(a, b=64):
    h, w = a.shape[0] // b, a.shape[1] // b
    return np.median(a[:h * b, :w * b].reshape(h, b, w, b).transpose(0, 2, 1, 3).reshape(h, w, -1)[..., ::3], -1)


def strips(f, n, step=94):
    with ThreadPoolExecutor(6) as ex:
        return np.concatenate(list(ex.map(f, range(0, n, step))))


def median(c):
    return strips(lambda i: np.median(c[:, i:i + 94], 0), c.shape[1])


def master(p):
    """A calibration file in camera counts. Ready-made masters may be stored from 0 to 1."""
    a = load(p)
    return a * 65535 if np.nanmax(a[::7, ::7]) <= 1.001 else a


def same(a, b):
    """Missing entries in ready-made masters do not count against them."""
    a, b = str(a or "").strip().lower(), str(b or "").strip().lower()
    return a in ("", "none") or b in ("", "none") or a.startswith(b[:12]) or b.startswith(a[:12])


def matches(c, light):
    """Same camera, gain, offset and size; a flat also needs the same telescope."""
    ok = c["size"] == light["size"] and same(c["camera"], light["camera"]) and (c["ready"] or c["bayer"] == light["bayer"])
    ok = ok and all(c[k] == light[k] or (c["ready"] and c[k] is None) for k in ("gain", "offset"))
    if c["kind"] == "flat":
        ok = ok and same(c["scope"], light["scope"]) and (abs(c["focal"] - light["focal"]) < 8 or (c["ready"] and not c["focal"]))
    return ok


def light_pattern(light):
    """Stored light pattern of a telescope (flats/*.json), for nights without flats."""
    for p in glob.glob(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/flats/*.json"):
        with open(p, encoding="utf8") as f:
            q = json.load(f)
        if (q["camera"] == light["camera"] and q["scope"] == light["scope"] and abs(q["focal"] - light["focal"]) < 8
                and tuple(q["size"]) == tuple(light["size"]) and q["first"] <= light["date"][:10] <= q["last"]):
            H, W = light["size"]
            u, v = np.arange(W) / (W / 2) - 1, np.arange(H)[:, None] / (H / 2) - 1
            V, k = np.zeros((H, W), "f4"), iter(q["coefficients"])
            for i in range(q["order"] + 1):
                for j in range(q["order"] + 1 - i):
                    V += (next(k) * u ** i * v ** j).astype("f4")
            return V, os.path.basename(p)
    return None, None


def masters(cal, frames, log):
    """Returns base level (bias or dark), flats per filter, bad pixels and the kind of flat used."""
    light = max(frames, key=lambda r: r["exp"])
    sets = {k: [c for c in cal if c["kind"] == k] for k in ("bias", "dark", "flat")}
    for k in sets:
        n = len(sets[k])
        sets[k] = [c for c in sets[k] if matches(c, light)]
        if n > len(sets[k]):
            log(f"   {n - len(sets[k])} {k} files do not match this camera/telescope setup: not used")
    sky = min(float(np.percentile(blocks(load(r["path"])), 2)) for r in frames[::max(1, len(frames) // 8)])

    # flats: neither overexposed nor nearly black; ready-made masters were checked when they were made
    F = {}
    for c in sets["flat"]:
        if c["ch"] not in USED:
            continue                                      # OIII, SII and other filters say nothing about these frames
        if c["ch"] not in {r["ch"] for r in frames} and any(x["ch"] in {r["ch"] for r in frames} for x in sets["flat"]):
            continue                                      # a filter that is not needed
        f = master(c["path"])
        if not c["ready"] and ((f > 65000).mean() > .01 or np.median(f) < 8000):
            log(f"   flat not used (badly exposed): {c['name']}")
        else:
            F.setdefault(c["ch"], []).append((f, c["ready"]))
    raw_flats = [f for v in F.values() for f, ready in v if not ready]

    # base level: bias, else a dark of the same exposure, else worked out from the data
    good = [c for c in sets["bias"] if np.median(master(c["path"])) < sky]    # brighter than the sky: light got in
    if sets["bias"] and len(good) < len(sets["bias"]):
        log(f"   {len(sets['bias']) - len(good)} of {len(sets['bias'])} bias files are brighter than the night sky"
            " (stray light): not used")
    D = [c for c in sets["dark"] if c["exp"] >= 30 and np.median(master(c["path"])) < sky + 3000]
    if len(D) < len(sets["dark"]):
        log(f"   {len(sets['dark']) - len(D)} dark files not used (too bright or too short)")
    ready = [c for c in D if c["ready"] and abs(c["exp"] - light["exp"]) < .1 * light["exp"]
             and np.median(master(c["path"])) < 1.03 * sky]        # through gas filters the sky is hardly brighter than a dark
    bad = None
    if good:
        base = np.mean([master(c["path"]) for c in good], 0)
        src = f"{len(good)} bias files, level {np.median(base):.0f}"
    elif ready:
        base = master(ready[0]["path"])
        src = f"master dark, {ready[0]['exp']:.0f} s, level {np.median(base):.0f}"
        d = base - nd.median_filter(base, 5)
        bad = abs(d) > 12 * mad(d[::3, ::3])
    else:
        level = None
        if raw_flats:                                     # sky = level + s * flat, solved for the level
            x = blocks(np.mean(raw_flats, 0)).ravel()
            v = []
            for r in frames[::max(1, len(frames) // 12)]:
                y = blocks(load(r["path"])).ravel()
                ok = y < np.percentile(y, 70)
                for _ in range(4):
                    k = np.polyfit(x[ok], y[ok], 1)
                    e = y - np.polyval(k, x)
                    ok = abs(e) < 2 * mad(e[ok])
                v.append(k[1] / (1 - k[0]))
            level = float(np.median(v))
        guess = float(light["offset"] or 0) * 40          # ZWO 14-bit cameras: 10 units x 4 per offset step
        if "ZWO" in str(light["camera"]) and 0 < guess < sky:
            src = f"base level {guess:.0f} from the camera offset" + (f" (flats suggest {level:.0f})" if level else "")
            level = guess
        elif level and 0 < level < sky:
            src = f"base level {level:.0f} estimated from flats and sky"
        else:
            level = sky * .97
            src = f"base level {level:.0f} (rough guess)"
        base = np.full(light["size"], level, "f4")
    log("   base: " + src)

    # raw darks: only the hot pixels are used, so a smooth light leak cannot do harm
    raw = [c for c in D if not c["ready"]]
    if bad is not None:
        src = "the master dark"
    elif len(raw) >= 3:
        t = max(set(c["exp"] for c in raw), key=lambda e: sum(c["exp"] == e for c in raw) - abs(e - 60) / 1e4)
        d = median(np.stack([load(c["path"]) for c in raw if c["exp"] == t])) - base
        for y, x in CFA:
            d[y::2, x::2] -= nd.gaussian_filter(nd.median_filter(d[y::2, x::2], 5), 12)
        bad = abs(d) > 100 * max(1, t / 60)
        src = "darks"
    else:
        pick = [r for r in frames if not r["short"]]
        pick = pick[::max(1, len(pick) // 16)][:20]
        if len(pick) >= 6:
            foot = SAME if light["osc"] else np.ones((3, 3), bool)

            def residual(r):
                a = load(r["path"])
                return np.clip(a - nd.median_filter(a, footprint=foot), -32000, 32000).astype("i2")
            with ThreadPoolExecutor(3) as ex:
                h = median(np.stack(list(ex.map(residual, pick)))).astype("f4")
            bad = abs(h - np.median(h)) > 7 * max(mad(h), h[abs(h) < 60].std())
            src = "light frames"
        else:
            bad = np.zeros(light["size"], bool)
            src = "nothing (too few frames)"
    log(f"   {int(bad.sum())} bad pixels found from {src}")

    parts = [(slice(y, None, 2), slice(x, None, 2)) for y, x in CFA] if light["osc"] else [(slice(None), slice(None))]
    made = {}
    for ch, v in F.items():
        v = [f if ready else f - base for f, ready in v]
        for f in v:
            for sl in parts:
                f[sl] /= np.median(f[sl][::8, ::8])
        f = median(np.stack(v)) if len(v) > 2 else np.mean(v, 0)
        if light["osc"]:
            for sl in parts:
                f[sl] = nd.gaussian_filter(nd.median_filter(f[sl], 3), 1.2)
        made[ch] = np.maximum(f, .2).astype("f4")
        log(f"   flat for {ch}: {len(v)} files")
    need = sorted({r["ch"] for r in frames})
    if made:                                              # a filter without its own flat borrows one: same optics
        spare = made.get("L", next(iter(made.values())))
        for c in need:
            if c not in made and not light["osc"]:
                log(f"   no flat for {c}: another filter's flat is used")
        return base.astype("f4"), {c: made.get(c, spare) for c in need}, bad, "flats"
    V, name = light_pattern(light)
    if V is not None:
        log(f"   no flats: using the stored light pattern {name} (corners {V[0, 0]:.2f} to {V[-1, -1]:.2f}); dust is not corrected")
        return base.astype("f4"), {c: V for c in need}, bad, "pattern"
    log("   no usable flats: dust and dark corners are not corrected")
    return base.astype("f4"), {}, bad, "none"
