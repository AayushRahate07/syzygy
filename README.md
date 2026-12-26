# Syzygy

*Where starlight falls into line.*

Syzygy takes the raw FITS frames of one target and produces a finished 16-bit picture. It rejects bad frames, picks
matching calibration files, aligns and stacks the rest, then renders the result with settings for galaxies, nebulae
or star clusters.

It works with colour (RGGB) and mono cameras, and stacks hundreds of frames without needing much memory. Brightness
and noise reduction are set from measurements of each picture, and the look can be changed per target with a small
settings file. The pictures come from fixed maths, not from generative AI.

![Nine targets: earlier separate scripts above, Syzygy below](pictures/comparison_closeups.jpg)

*In each pair: an earlier version above, Syzygy below.*

## Use

Target folders are only read; everything is written to `output/<target>`.

    python run.py auto    "../M27"      check + stack + preview
    python run.py check   "../M27"      only judge the frames
    python run.py stack   "../M27"      calibrate, align and stack
    python run.py preview "../M27"      render again after changing settings (no new stack)
    python run.py final   "../M27"      16-bit TIFF + PNG and JPG

Needs Python 3 with numpy, scipy, astropy, pillow and numba:

    python -m pip install -r requirements.txt

Run one target at a time. Frames are stacked from temporary files, so memory use stays small however many frames
there are; disk space for them is checked first (40 colour frames: 2 GB, 280 mono frames of 16 megapixels: 9 GB) and
they are deleted afterwards.

## Folders

Put this folder next to the target folders; frames go into `<target>/data/lights` (mono cameras may use `L`, `R`,
`G`, `B` below that) and calibration files into `data/bias`, `data/darks` and `data/flats`:

    M27/data/lights/*.fits
    M27/data/flats/*.fits
    syzygy/run.py

Examples made with it are in `pictures/`.

## What it decides by itself

| Step | Rule | File |
|---|---|---|
| Target, type, size | folder name, FITS OBJECT, then telescope position, in a small built-in catalogue | `engine/catalog.py` |
| Bad frames | star size, roundness and concentration, compared with the better frames of the same filter | `engine/frames.py` |
| Alignment | star patterns, also after the mount turned the picture by 180 degrees; copies of a file count once | `engine/frames.py` |
| Calibration files | same camera, gain, offset, telescope and filter; raw files or ready-made masters; badly exposed ones are left out | `engine/calibration.py` |
| No flats | a stored light pattern of the telescope, if there is one for that setup and date (`flats/*.json`) | `engine/calibration.py` |
| Stacking | weights by noise and sharpness, rejects outliers and cloudy frames, short frames fill burnt-out stars | `engine/stack.py` |
| Colours | red, green and blue are lined up tile by tile, then balanced on field stars | `engine/prepare.py` |
| Galaxies | finds all galaxies in the field, tells spirals from smooth ones, keeps knots and cores, removes specks | `engine/galaxy.py` |
| Nebulae | with Ha: hydrogen makes the picture and G and B add oxygen; without: all colours together | `engine/nebula.py` |
| Star clusters | no star is ever removed; one stretch for the whole picture | `engine/cluster.py` |

## Changing the look

Create or edit `targets/<folder name>.json`. Only list what you want to change:

    {
      "calibration_from": "../M27",
      "reject": ["_0009"],
      "keep": [],
      "type": "nebula",
      "settings": { "saturation": 0.9, "object_level": 0.45, "sky_brightness": 0.03 }
    }

Every value is limited to the safe range in `LIMITS` (`engine/settings.py`); unknown names are ignored
with a message. Each preview also saves a `preview<N>.json` with the settings and measured quality.

## Limits

- Colour cameras: RGGB only. Tested with ZWO ASI533 (mono and colour) and ASI1600 mono.
- The catalogue has about 55 objects; others are treated as galaxies unless `type` is set.
- Star clusters have only been tested on M13. Ha is ignored for galaxies and clusters.
- Hydrogen colour is a fixed, measured colour, not taken from each data set.
- Without flats dust shadows stay, and very faint outer glow may be lost.
