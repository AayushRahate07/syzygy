"""Sort files by their headers, measure stars, choose bad frames, align."""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits
from scipy import ndimage as nd
from scipy.spatial import cKDTree

SKIP = {"final", "preview", "previews", "stacks", "tonedown", "output", "process", "work"}
WORKERS = 4


def mad(a):
    return 1.4826 * np.median(abs(a - np.median(a)))


USED = ("L", "R", "G", "B", "Ha", "OIII", "SII", "RGB")   # channels the pipeline can work with
NARROW = ("Ha", "OIII", "SII")                            # light of a single gas


def channel(name, osc):
    """Channel of a filter name. A filter it does not know keeps its own name: it must never pass for L."""
    low = name.lower().replace("-", " ").replace("_", " ").split()
    if "ha" in low or "halpha" in low or low == ["h"] or low[:2] == ["h", "alpha"]:
        return "Ha"
    word = "".join(low)
    for gas, names in (("OIII", ("oiii", "o3")), ("SII", ("sii", "s2"))):
        if word.startswith(names):
            return gas
    if osc:
        return "RGB"
    known = {"l": "L", "lum": "L", "luminance": "L", "clear": "L", "none": "L", "r": "R", "red": "R", "g": "G", "green": "G",
             "b": "B", "blue": "B"}
    if "uv" in low and "ir" in low:                       # a UV/IR blocking filter lets all visible light through
        return "L"
    return known.get(low[0] if low else "l", name)


def describe(path):
    h = fits.getheader(path)
    if h.get("NAXIS") != 2 or "NCOMBINE" in h:
        return None
    text = (str(h.get("IMAGETYP", "")) + " " + os.path.basename(os.path.dirname(path))).lower()
    exp = float(h.get("EXPTIME", h.get("EXPOSURE", 0)) or 0)
    kind = "light"
    for k in ("flat", "bias", "dark"):
        if k in text:
            kind = k
            break
    if kind == "dark" and exp < .001:
        kind = "bias"
    osc = bool(str(h.get("BAYERPAT", "") or "").strip())
    ch = channel(str(h.get("FILTER", "") or "").strip(), osc)
    return dict(path=path, name=os.path.splitext(os.path.basename(path))[0], kind=kind, exp=exp, osc=osc, ch=ch,
                bayer=str(h.get("BAYERPAT", "") or "").strip(), camera=h.get("INSTRUME"), gain=h.get("GAIN"),
                offset=h.get("OFFSET"), scope=h.get("TELESCOP"), focal=float(h.get("FOCALLEN") or 0),
                pix=float(h.get("XPIXSZ") or 0), egain=float(h.get("EGAIN") or 1), object=str(h.get("OBJECT", "")),
                date=str(h.get("DATE-OBS", "")), ready="master" in text or "NCOMBINE" in h,
                ra=h.get("RA"), dec=h.get("DEC"), size=(h["NAXIS2"], h["NAXIS1"]))


def scan(folder):
    out, seen = [], set()
    for p in sorted(glob.glob(folder + "/**/*.fit*", recursive=True)):
        rel = os.path.relpath(p, folder).lower().split(os.sep)
        if not SKIP & set(rel[:-1]):
            r = describe(p)
            if r and (r["name"], r["date"], r["ch"], r["exp"]) not in seen:    # copies in two folders count once
                seen.add((r["name"], r["date"], r["ch"], r["exp"]))
                out.append(r)
    return out


def star_plane(r, a):
    """Image used to measure stars, its pixel step and its offset on the full grid."""
    if not r["osc"]:
        return a, 1, 0.
    if r["ch"] == "Ha":
        return a[0::2, 0::2], 2, 0.
    return (a[0::2, 1::2] + a[1::2, 0::2]) / 2, 2, .5


def smooth_sky(p, b=16):
    s = nd.median_filter(p[::b, ::b], 9)
    return nd.zoom(s, (p.shape[0] / s.shape[0], p.shape[1] / s.shape[1]), order=1)


def measure(r):
    a = fits.getdata(r["path"]).astype("f4")
    p, k, off = star_plane(r, a)
    s = p - smooth_sky(p)
    n = mad(s[::3, ::3])
    ys, xs = np.where(s > 8 * n)                          # hot pixels: bright, but their neighbours are not
    around = np.stack([s[np.clip(ys + a, 0, s.shape[0] - 1), np.clip(xs + b, 0, s.shape[1] - 1)]
                       for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b])
    hot = around.max(0) < .15 * s[ys, xs] + 2.5 * n
    s[ys[hot], xs[hot]] = np.median(around[:, hot], 0)
    w = 2 if k == 1 else 1
    sg = nd.gaussian_filter(s, 1.5 if k == 1 else 1)
    R = 10 * w
    ys, xs = np.where((sg == nd.maximum_filter(sg, 8 * w + 1)) & (sg > 8 * mad(sg[::3, ::3])))
    ok = (np.minimum(ys, xs) > R + 1) & (ys < p.shape[0] - R - 2) & (xs < p.shape[1] - R - 2)
    ys, xs = ys[ok], xs[ok]
    Y, X = np.mgrid[-R:R + 1, -R:R + 1]
    rad = np.hypot(Y, X)
    G = np.exp(-rad ** 2 / (2 * (2. * w) ** 2))
    stars, cuts = [], []
    tree = cKDTree(np.c_[xs, ys]) if len(xs) else None
    for i in np.argsort(-sg[ys, xs])[:500]:
        y, x = ys[i], xs[i]
        c = s[y - R:y + R + 1, x - R:x + R + 1]
        c = c - np.median(c[rad > .8 * R])
        if p[y - 2:y + 3, x - 2:x + 3].max() > 50000 or (c > .5 * c[R, R]).sum() < (3 + w if not r["osc"] else 3 * w * w):   # mono: single hot pixels are gone already
            continue
        t = np.clip(c, 0, None) * G
        cy, cx = (t * Y).sum() / t.sum(), (t * X).sum() / t.sum()
        stars.append((k * (x + cx) + off, k * (y + cy) + off, float(c[R, R])))
        half = (c > .5 * c[R, R]).sum()
        if len(cuts) < 60 and c[R, R] > 25 * n and half < 90 * w * w and tree.query((x, y), k=2)[0][1] > 1.2 * R:
            cuts.append(nd.shift(c, (-cy, -cx), order=1) / t.sum())
    out = dict(r, stars=stars, n=len(stars), sky=float(np.median(a)), noise=float(n) * 1.,
               major=99., ratio=0., conc=0.)
    if len(cuts) >= 5:
        m = np.median(cuts, 0)                            # the typical star of this frame
        m = m - np.median(m[rad > .8 * R])
        t = np.clip(m - .02 * m.max(), 0, None) * (rad < .8 * R)
        t /= t.sum()
        cy, cx = (t * Y).sum(), (t * X).sum()
        e = np.linalg.eigvalsh([[(t * (Y - cy) ** 2).sum(), (t * (Y - cy) * (X - cx)).sum()],
                                [(t * (Y - cy) * (X - cx)).sum(), (t * (X - cx) ** 2).sum()]])
        out.update(major=float(2.355 * k * np.sqrt(e[1])), ratio=float(np.sqrt(max(e[0], 0) / e[1])),
                   conc=float(m[rad <= 3 * w].sum() / m[rad < .8 * R].sum()))
    return out


def judge(frames, force_reject=(), force_keep=()):
    """Compare each frame with the better ones of its own group (same filter, similar exposure)."""
    groups = {}
    for r in frames:
        long = max(x["exp"] for x in frames if x["ch"] == r["ch"])
        r["short"] = r["exp"] < long / 10
        groups.setdefault((r["ch"], r["short"]), []).append(r)
    for g in groups.values():
        ref = np.percentile([r["major"] for r in g], 30)
        con = np.percentile([r["conc"] for r in g], 70)
        for r in g:
            r["bad"], r["why"] = False, ""
            if r["n"] < 12:
                r["bad"], r["why"] = True, "too few stars"
            elif len(g) > 2:
                size, c = r["major"] / ref, r["conc"] / con
                r["score"] = float(size / max(c, .1) ** .5 / max(r["ratio"], .1) ** .5)
                if size > 1.18 and r["ratio"] < .72:
                    r["bad"], r["why"] = True, "stretched stars"
                elif c < .80:
                    r["bad"], r["why"] = True, "trailed or blurred stars"
                elif size > 1.45:
                    r["bad"], r["why"] = True, "blurred stars"
        worst = sorted((r for r in g if r["bad"] and "score" in r), key=lambda r: -r["score"])
        for r in worst[int(np.ceil(.4 * len(g))):]:       # never throw away more than 40 %
            r["bad"], r["why"] = False, "poor, but kept"
        for r in g:
            if any(x in r["path"] for x in force_reject):
                r["bad"], r["why"] = True, "rejected by you"
            if any(x in r["path"] for x in force_keep):
                r["bad"], r["why"] = False, "kept by you"
    return frames


def match(s, xy, tree):
    """Affine matrix that puts star list s onto the reference list, and the number of matching stars."""
    D = (xy[None, :150] - s[:150, None]).reshape(-1, 2)
    votes = cKDTree(D).query_ball_point(D, 5, return_length=True)
    M = np.array([[1, 0], [0, 1], D[votes.argmax()]])
    P = np.c_[s, np.ones(len(s))]
    for tol in (12, 4, 2, 1.6):
        q, j = tree.query(P @ M)
        ok = q < tol
        if ok.sum() < 6:
            return 0, M
        M = np.linalg.lstsq(P[ok], xy[j[ok]], rcond=None)[0]
    q, _ = tree.query(P @ M)
    return int((q < 1.6).sum()), M


def align_all(frames):
    good = [r for r in frames if not r["bad"] and not r["short"]]
    pool = [r for r in good if r["ch"] in ("L", "RGB")] or [r for r in good if r["ch"] == "G"] or [r for r in good if r["ch"] == "Ha"] or good
    ref = min(pool, key=lambda r: r["major"] / r["ratio"] ** .5)
    xy = np.array(ref["stars"])[:, :2]
    tree = cKDTree(xy)
    H, W = ref["size"]
    turn = np.array([[-1, 0, 0], [0, -1, 0], [W - 1, H - 1, 1.]])
    for r in frames:
        s = np.array(r["stars"]).reshape(-1, 3)[:, :2]
        r["matched"], r["M"], r["flip"] = 0, None, False
        if len(s) < 8:
            r["bad"], r["why"] = True, "too few stars to align"
            continue
        n, M = match(s, xy, tree)
        if n < 25:                                        # the mount turns the picture by 180 degrees at the meridian
            n2, M2 = match((W - 1, H - 1) - s, xy, tree)
            if n2 > n:
                n, M, r["flip"] = n2, turn @ M2, True
        r["matched"], r["M"] = n, M
        if n < 10:
            r["bad"], r["why"] = True, "could not be aligned"
    return ref


def check(lights, opt):
    with ProcessPoolExecutor(WORKERS) as ex:
        frames = list(ex.map(measure, lights))
    judge(frames, opt.get("reject", ()), opt.get("keep", ()))
    return frames, align_all(frames)
