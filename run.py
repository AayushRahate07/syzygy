"""
Syzygy - RAW frames to finished image with fixed maths; settings come from presets.

    python run.py check   "<target folder>"     identify the target, judge frames
    python run.py stack   "<target folder>"     calibrate, align, stack
    python run.py preview "<target folder>"     render a new numbered preview
    python run.py final   "<target folder>"     16-bit TIFF + PNG and JPG
    python run.py auto    "<target folder>"     check + stack + preview

Target folders are only read. Results go to output/<target>. To change the look, edit
targets/<target>.json. Needs numpy, scipy, astropy, pillow.
"""
import json
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine  # noqa: E402,F401
import numpy as np  # noqa: E402

from PIL import Image  # noqa: E402

from engine import catalog, export, frames as fr, render, settings, stack  # noqa: E402

np.seterr(all="ignore")
warnings.filterwarnings("ignore")


def log(x):
    print(x, flush=True)


class Target:
    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        if not os.path.isdir(self.folder):
            sys.exit(f"Folder not found: {folder}")
        self.name = os.path.basename(self.folder)
        self.json = f"{HERE}/targets/{self.name}.json"
        self.out = f"{HERE}/output/{self.name}"
        os.makedirs(self.out, exist_ok=True)
        self.opt = settings.options(self.json)
        files = fr.scan(self.folder)
        self.lights = [f for f in files if f["kind"] == "light"]
        fits = lambda f: f["ch"] in fr.USED and not (f["osc"] and f["ch"] in ("OIII", "SII"))
        other = [f["ch"] for f in self.lights if not fits(f)]
        if other:
            log(f"   {len(other)} frames left out, filter not supported: {', '.join(sorted(set(other)))}")
            self.lights = [f for f in self.lights if fits(f)]
        if not self.lights:
            sys.exit("No light frames found.")
        self.cal = [f for f in files if f["kind"] != "light"]
        extra = self.opt.get("calibration_from")
        if extra:
            self.cal += [f for f in fr.scan(os.path.join(self.folder, extra)) if f["kind"] != "light"]
        a = self.lights[0]
        num = lambda v: float(v) if isinstance(v, (int, float)) else None
        self.obj, how = catalog.identify([self.name] + [a["object"]], num(a["ra"]), num(a["dec"]))
        self.kind = self.opt.get("type") or (self.obj["type"] if self.obj else "unknown")
        if {f["ch"] for f in self.lights} <= set(fr.NARROW):   # only gas filters: whatever its name, it is a nebula
            self.kind = "nebula"
        self.scale = 206.265 * a["pix"] / a["focal"] if a["focal"] and a["pix"] else None
        log(f"{self.name}: {self.obj['name'] if self.obj else 'unknown object'} ({self.kind}, found by {how}), "
            f"{len(self.lights)} lights, {'colour' if a['osc'] else 'mono'} camera, "
            f"{self.scale or 0:.2f} arcsec/pixel, {len(self.cal)} calibration files")


def check(t):
    log("1. Judging and aligning frames")
    frames, ref = fr.check(t.lights, t.opt)
    for r in frames:
        log(f"   {r['ch']:<3} {r['exp']:>4.0f}s {r['name'][-34:]:<34} stars {r['n']:<4} size {r['major']:.1f} "
            f"round {r['ratio']:.2f} conc {r['conc']:.2f} matched {r['matched']:<4}"
            f"{'REJECTED: ' if r['bad'] else 'ok '}{r['why']}")
    with open(t.out + "/frames.json", "w", encoding="utf8") as f:
        json.dump(dict(reference=ref["name"], frames=[
            {k: r[k] for k in ("name", "ch", "exp", "n", "major", "ratio", "conc", "flip", "bad", "why")} for r in frames]),
            f, indent=1)
    return frames, ref


def make_stack(t, s):
    frames, ref = check(t)
    stack.run(t, frames, ref, s, log)


def same_frames(t):
    """Stop if the stacks were made from other files than the folder holds now."""
    p = t.out + "/frames.json"
    if os.path.exists(p):
        with open(p, encoding="utf8") as f:
            old = {r["name"] for r in json.load(f)["frames"]}
        if old != {r["name"] for r in t.lights}:
            sys.exit(f"The light frames of {t.name} changed since the last stack. Run the stack stage again,\n"
                     f"or rename output/{t.name} first if you want to keep the old result.")


def make_preview(t, s):
    log("5. Rendering")
    a, (x, y, r), quality = render.render(t, s, log)
    k = 1
    while os.path.exists(f"{t.out}/preview{k}_full.jpg"):
        k += 1
    im = Image.fromarray((a * 255 + .5).astype("u1"))
    im.save(f"{t.out}/preview{k}_full.jpg", quality=95, subsampling=0)
    w, h = min(int(1.15 * r), im.width // 2), min(int(r), im.height // 2)
    x, y = min(max(x, w), im.width - w), min(max(y, h), im.height - h)
    im.crop((x - w, y - h, x + w, y + h)).save(f"{t.out}/preview{k}_closeup.jpg", quality=96, subsampling=0)
    with open(f"{t.out}/preview{k}.json", "w", encoding="utf8") as f:
        json.dump(dict(settings=s, quality=quality), f, indent=1)
    log(f"   {json.dumps(quality)}")
    log(f"   saved output/{t.name}/preview{k}_full.jpg and _closeup.jpg")


def make_final(t, s):
    a, _, _ = render.render(t, s, log)
    k = 1
    while any(os.path.exists(f"{t.out}/{t.name}_final{k}{e}") for e in (".jpg", "_16bit.tif", "_16bit.png")):
        k += 1
    export.save_images(a, f"{t.out}/{t.name}_final{k}")
    log(f"   saved output/{t.name}/{t.name}_final{k} (.jpg, _16bit.tif, _16bit.png)")


def main():
    stages = ("check", "stack", "preview", "final", "auto")
    if len(sys.argv) != 3 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    stage, t = sys.argv[1], Target(sys.argv[2])
    s, notes = settings.resolve(t.kind, t.json)
    for x in notes:
        log("   SETTINGS: " + x)
    if stage == "check":
        check(t)
    if stage in ("stack", "auto"):
        make_stack(t, s)
    if stage in ("preview", "final"):
        same_frames(t)
    if stage in ("preview", "auto"):
        make_preview(t, s)
    if stage == "final":
        make_final(t, s)


if __name__ == "__main__":
    main()
