"""Presets per kind of object, safe limits, and optional per-target overrides (JSON)."""
import json
import os

DEFAULT = dict(
    clip_sigma=3.0,           # outlier rejection while stacking
    size_factor=1.3,          # nebula radius used, compared with the catalogue radius
    noise=1.2,                # strength of noise reduction
    grain=.22,                # share of the natural grain that stays; without any the sky looks like plastic
    star_limit=4.0,           # faintest star that is separated, x noise
    sharpen_steps=5,          # Richardson-Lucy steps (0 = off)
    object_level=.40,         # brightness of the typical part of the object, 0-1
    sky_brightness=.026,      # brightness of the empty sky, 0-1
    glow_gamma=1.18,          # galaxies and gas filters: above 1 pushes the faintest glow down (no haze)
    core_protection=1.2,      # galaxies: higher keeps more detail in very bright centres
    stretch_soft=2.2,         # start of the arcsinh curve, x noise
    contrast_small=.12,       # local contrast at about 5, 15 and 45 pixels
    contrast_medium=.30,
    contrast_large=.25,
    saturation=1.2,
    star_strength=.72, star_soft=28.0, star_saturation=.95,
    warmth=1.0,               # star clusters only: above 1 is warmer, below 1 bluer
    teal=1.0,                 # strength of oxygen light in nebulae with Ha data
    hubble=0,                 # 1: false colours (sulphur red, hydrogen green, oxygen blue) for Ha + OIII + SII
    ha_red=.88, ha_green=.39, ha_blue=.355,         # colour of hydrogen light (measured in NGC 6888)
)
LIMITS = dict(
    clip_sigma=(2.5, 6), size_factor=(.8, 3), noise=(.3, 2.5), grain=(0, 1), star_limit=(2.5, 12), sharpen_steps=(0, 15),
    object_level=(.15, .7), sky_brightness=(.015, .16), glow_gamma=(.8, 1.8), core_protection=(0, 4), stretch_soft=(.8, 12),
    contrast_small=(0, .6), contrast_medium=(0, .8), contrast_large=(0, .8), saturation=(0, 2.2), star_strength=(.3, 1.2),
    star_soft=(3, 60), star_saturation=(0, 1.8), warmth=(.85, 1.2), teal=(0, 2), hubble=(0, 1), ha_red=(.5, 1), ha_green=(.1, .6),
    ha_blue=(.1, .6))
PRESETS = dict(
    galaxy={},
    nebula=dict(noise=.9, object_level=.49, sky_brightness=.05, stretch_soft=5.0, contrast_small=.08, contrast_medium=.18,
                contrast_large=.15, saturation=.95, star_strength=.86, star_soft=30.0, star_saturation=.65, glow_gamma=1.4),
    # clusters use only these values
    cluster=dict(sky_brightness=.024, noise=1.0, saturation=1.3, star_strength=1.0, star_soft=14.0, warmth=1.035),
    comet=dict(object_level=.36, sharpen_steps=2, contrast_small=.08, contrast_medium=.15, contrast_large=.12, saturation=.85,
               star_strength=.9, star_soft=18.0),
    # new kinds: same looks as their parent kind for now; tune each one on its own test picture
    globular=dict(sky_brightness=.024, noise=1.0, saturation=1.3, star_strength=1.0, star_soft=14.0, warmth=1.035),
    open=dict(sky_brightness=.024, noise=1.0, saturation=1.3, star_strength=1.0, star_soft=14.0, warmth=1.035),
    planetary=dict(noise=.9, object_level=.49, sky_brightness=.05, stretch_soft=5.0, contrast_small=.08, contrast_medium=.18,
                   contrast_large=.15, saturation=.95, star_strength=.86, star_soft=30.0, star_saturation=.65, glow_gamma=1.4),
    unknown={})


def resolve(kind, override_file=None):
    """Preset + the target's own JSON. Every value is checked against LIMITS."""
    s = {**DEFAULT, **PRESETS.get(kind, PRESETS["unknown"])}
    notes = []
    if override_file and os.path.exists(override_file):
        with open(override_file, encoding="utf8") as f:
            extra = json.load(f)
        for k, v in extra.get("settings", {}).items():
            if k not in LIMITS or isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
                notes.append(f"ignored unknown or invalid setting {k}={v!r}")
                continue
            lo, hi = LIMITS[k]
            s[k] = min(max(v, lo), hi)
            if s[k] != v:
                notes.append(f"{k}={v} is outside the safe range, using {s[k]}")
    s["sharpen_steps"] = int(s["sharpen_steps"])
    return s, notes


def options(override_file):
    """Non-numeric choices: extra calibration folder, forced rejects or keeps, object type."""
    if not os.path.exists(override_file):
        return {}
    with open(override_file, encoding="utf8") as f:
        d = json.load(f)
    return {k: d[k] for k in ("calibration_from", "reject", "keep", "type") if k in d}
