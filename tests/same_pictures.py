"""Safety test: does the current code still give the approved pictures?

    python tests/same_pictures.py <folder with stacked targets> [target ...]

Renders each target from its finished stacks (<folder>/<target>/stacks) and compares it with pictures/<target>.jpg.
Nothing is written into the folder. Ends with an error code if a picture changed."""
import glob
import io
import os
import sys
import time
import warnings
from types import SimpleNamespace

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402
from PIL import Image  # noqa: E402

from engine import catalog, render, settings  # noqa: E402

ALLOWED = .1                                              # mean difference, 0-255, in the whole picture and in its bright parts

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    warnings.filterwarnings("ignore")
    names = sys.argv[2:] or sorted(os.path.basename(p)[:-4] for p in glob.glob(HERE + "/pictures/*.jpg"))
    failed = 0
    for name in names:
        out = f"{sys.argv[1]}/{name}"
        if not os.path.exists(out + "/stacks/G.fit"):
            continue
        start, h = time.time(), fits.getheader(out + "/stacks/G.fit")
        obj, _ = catalog.identify([name, str(h.get("OBJECT", ""))])
        t = SimpleNamespace(out=out, name=name, obj=obj, kind=obj["type"] if obj else "unknown",
                            scale=206.265 * h["XPIXSZ"] / h["FOCALLEN"])
        s, _ = settings.resolve(t.kind, f"{HERE}/targets/{name}.json")
        a, _, _ = render.render(t, s, lambda x: None)
        b = np.asarray(Image.open(f"{HERE}/pictures/{name}.jpg").convert("RGB")).astype("f4")
        f = io.BytesIO()                                  # saved the same way as the approved one, or JPG losses count
        Image.fromarray((a * 255 + .5).astype("u1")).save(f, "JPEG", quality=95, subsampling=0)
        a = np.asarray(Image.open(f)).astype("f4")
        same = a.shape == b.shape
        d = float("nan")
        if same:
            e = abs(a - b).mean(-1)
            d = float(max(e.mean(), e[b.max(-1) > 40].mean()))        # a black sky must not hide a changed object
        bad = not same or d > ALLOWED
        failed += bad
        print(f"{'CHANGED' if bad else 'same   '} {name:<12} difference {d:.2f} of 255, {time.time() - start:.0f} s", flush=True)
    sys.exit(1 if failed else 0)
