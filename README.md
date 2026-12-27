<h1 align="center">Syzygy</h1>

<p align="center"><em>Starlight stacked</em></p>

<p align="center">
Syzygy takes the raw FITS frames of one target and produces a finished 16-bit picture. It rejects bad frames, picks
matching calibration files, aligns and stacks the rest, then renders the result with settings for galaxies, nebulae,
star clusters or comets.

It works with colour (RGGB) and mono cameras, and stacks hundreds of frames without needing much memory. Brightness
and noise reduction are set from measurements of each picture, and the look can be changed per target with a small
settings file. The pictures come from fixed maths, not from generative AI.
</p>

---

## 🖼️ Gallery

Every picture below was made with Syzygy from raw frames. Click one to see it full size.

<table align="center">
  <tr>
    <td align="center"><a href="pictures/M101.jpg"><img src="pictures/gallery/M101.jpg" width="180" height="180" alt="M101"></a><br><small><b>M101</b></small></td>
    <td align="center"><a href="pictures/M13.jpg"><img src="pictures/gallery/M13.jpg" width="180" height="180" alt="M13"></a><br><small><b>M13</b></small></td>
    <td align="center"><a href="pictures/M27.jpg"><img src="pictures/gallery/M27.jpg" width="180" height="180" alt="M27"></a><br><small><b>M27</b></small></td>
    <td align="center"><a href="pictures/M51.jpg"><img src="pictures/gallery/M51.jpg" width="180" height="180" alt="M51"></a><br><small><b>M51</b></small></td>
  </tr>
  <tr>
    <td align="center"><a href="pictures/M63.jpg"><img src="pictures/gallery/M63.jpg" width="180" height="180" alt="M63"></a><br><small><b>M63</b></small></td>
    <td align="center"><a href="pictures/NGC%206823.jpg"><img src="pictures/gallery/NGC6823.jpg" width="180" height="180" alt="NGC 6823"></a><br><small><b>NGC 6823</b></small></td>
    <td align="center"><a href="pictures/NGC%206888.jpg"><img src="pictures/gallery/NGC6888.jpg" width="180" height="180" alt="NGC 6888"></a><br><small><b>NGC 6888</b></small></td>
    <td align="center"><a href="pictures/Trifid.jpg"><img src="pictures/gallery/Trifid.jpg" width="180" height="180" alt="Trifid"></a><br><small><b>Trifid</b></small></td>
  </tr>
  <tr>
    <td align="center"><a href="pictures/NGC%207380.jpg"><img src="pictures/gallery/NGC7380.jpg" width="180" height="180" alt="NGC 7380"></a><br><small><b>NGC 7380 · Wizard Nebula</b></small></td>
    <td align="center"><a href="pictures/Comet%20Nishimura.jpg"><img src="pictures/gallery/Nishimura.jpg" width="180" height="180" alt="Comet Nishimura"></a><br><small><b>Comet Nishimura (C/2023 P1)</b></small></td>
    <td align="center"><a href="pictures/Tadpole%20Nebula%20natural.jpg"><img src="pictures/gallery/TadpoleNatural.jpg" width="180" height="180" alt="Tadpole Nebula, natural colour"></a><br><small><b>Tadpole Nebula · natural</b></small></td>
    <td align="center"><a href="pictures/Tadpole%20Nebula%20Hubble%20style.jpg"><img src="pictures/gallery/TadpoleHubble.jpg" width="180" height="180" alt="Tadpole Nebula, Hubble style"></a><br><small><b>Tadpole Nebula · Hubble style</b></small></td>
  </tr>
</table>

---

## 🚀 Use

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

## 📁 Folders

Put this folder next to the target folders; frames go into `<target>/data/lights` (mono cameras may use `L`, `R`,
`G`, `B` below that) and calibration files into `data/bias`, `data/darks` and `data/flats`:

    M27/data/lights/*.fits
    M27/data/flats/*.fits
    syzygy/run.py

Examples made with it are in `pictures/`.

## 🧭 What it decides by itself

| Step | Rule | File |
|---|---|---|
| 🎯 Target, type, size | folder name, FITS OBJECT, then telescope position; names are matched against a hand-made list and about 12,000 NGC, IC and Messier objects. Types: galaxy, nebula, planetary nebula, globular cluster, open cluster, comet | `engine/catalog.py` |
| 🧹 Bad frames | star size, roundness and concentration, compared with the better frames of the same filter | `engine/frames.py` |
| 📐 Alignment | star patterns, also after the mount turned the picture by 180 degrees; copies of a file count once | `engine/frames.py` |
| 🧪 Calibration files | same camera, gain, offset, telescope and filter; raw files or ready-made masters; badly exposed ones are left out | `engine/calibration.py` |
| 🌫️ No flats | a stored light pattern of the telescope, if there is one for that setup and date (`flats/*.json`) | `engine/calibration.py` |
| 🧮 Stacking | weights by noise and sharpness, rejects outliers and cloudy frames, short frames fill burnt-out stars | `engine/stack.py` |
| 🎨 Colours | red, green and blue are lined up tile by tile, then balanced on field stars | `engine/prepare.py` |
| 🌀 Galaxies | finds all galaxies in the field, tells spirals from smooth ones, keeps knots and cores, removes specks | `engine/galaxy.py` |
| 🌸 Nebulae | edited without stars, which are added back at the end; with Ha: hydrogen makes the picture and G and B add oxygen; without: all colours together | `engine/nebula.py` |
| 🔴 Gas filters | Ha, OIII and SII without any colour frames: brightness from all gases, colour from the gas that dominates | `engine/narrow.py` |
| ✨ Star clusters | no star is ever removed; one stretch for the whole picture | `engine/cluster.py` |
| ☄️ Comets | recognised by name (such as C/2023 P1); followed through all frames, so that comet and stars are both sharp | `engine/comet.py` |

---

## ☄️ How it improves: the comet

Every new kind of target shows what is still missing. Comet C/2023 P1 (Nishimura) was a surprise test: twenty frames
of one minute, taken with the comet only 11 to 15 degrees above the horizon.

<p align="center">
  <img src="pictures/comet_before_after.jpg" alt="Comet Nishimura before and after comet mode" width="90%">
</p>

| | Before | After |
|---|---|---|
| Alignment | on the stars only, so the moving head landed in a new place in every frame | on the comet (11.7 pixels per minute, followed to 0.7 pixels) and on the stars |
| Head | striped, with holes where its centre was removed as if it were a star | one clean glow |
| Tail | smeared | separate rays |
| Flats | OIII and SII flats were mixed into L | each filter uses its own flat |

Both pictures come from the same raw frames. Still visible: a faint smear below the brightest stars and a faint dust
shadow at the top right.

## 🌸 How it improves: the Tadpole Nebula

IC 410 through gas filters only: 53 frames of Ha, 64 of OIII and 65 of SII, five minutes each, about 15 hours in all.

<p align="center">
  <img src="pictures/tadpole_before_after.jpg" alt="Tadpole Nebula before and after" width="90%">
</p>

| | Before | After |
|---|---|---|
| Filters | OIII and SII could not be used | Ha, OIII and SII, each with its own flat |
| Edges | bright haze: the camera's own glow during long exposures | removed with the master dark, which had been skipped because the sky was no brighter than the dark itself |
| Colour | the gases were added up, so everything turned pale where they overlap | the strongest gas at each place decides the colour |
| Detail | smoothed equally in all filters | the cleanest gas, here hydrogen, carries the fine detail |

Two colour styles: *natural* (hydrogen red, oxygen teal, with the contrast between them raised) is the default. *Hubble
style* (sulphur red, hydrogen gold, oxygen blue) is false colour; switch it on in `targets/<folder name>.json`:

    { "settings": { "hubble": 1 } }

Still visible: stars take on a slight tint, and there is some fine grain at full size.

## 🌟 How it improves: the Wizard Nebula

NGC 7380 in red, green and blue: 69 frames of two minutes, taken in very steady air.

<p align="center">
  <img src="pictures/wizard_before_after.jpg" alt="Wizard Nebula before and after" width="90%">
</p>

| | Before | After |
|---|---|---|
| Finding stars | very sharp stars were taken for hot pixels: 19 found in the best frame, and stacking failed | 283 found in the same frame |
| Faint stars | 15,834 stars removed; the faint ones stayed in the nebula and were coloured and sharpened with it | a second search for small round points, on mono data, removes about 16,000 more |
| Bright stars | only their cores were removed; glow and spikes were sharpened like gas and broke into splinters and rings | taken out whole, with glow and spikes, and added back unsharpened |
| Look | stars as bright as the nebula | dimmed for this target in `targets/NGC 7380.json` |

The left picture was made after the first fix. The spikes are real: they come from the telescope. Still visible: gas that
is a little soft at full size, and a blue glare at the right edge from a bright star just outside the picture.

## 💫 Star diffraction spikes

Bright stars in mono nebulae are now taken out whole: their core, glow and diffraction spikes. The glow is measured on
the brightest stars and subtracted, so no disc is cut out of the gas, and the stars are added back unsharpened. This
stops the sharpening from turning spikes into shards and rings. It is used only for mono nebulae (the Wizard Nebula
so far). Colour nebulae, the narrowband Tadpole and galaxies still use the earlier star method, which can still leave
rings around bright stars; a test of the new method on a colour nebula is the next step.

The same change to hot-pixel detection also affects mono stacks only: a mono M63 stacked again from RAW differs from
the approved picture by about 1 out of 255. Colour frames give the same keep-or-reject verdicts as before.

## 🎛️ Changing the look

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

## ⚠️ Limits

- Colour cameras: RGGB only. Tested with ZWO ASI533 (mono and colour) and ASI1600 mono.
- Objects not in the catalogue are treated as galaxies unless `type` is set. Position matching uses only the hand-made list of about 55 objects.
- Star clusters have only been tested on M13, comets only on C/2023 P1. Ha is ignored for galaxies, clusters and comets.
- The diffraction-spike method applies to mono nebulae only (tested on NGC 7380).
- Filters: L, R, G, B, Ha, OIII and SII; frames through others are left out with a message. OIII and SII are used only
  without colour frames, need a mono camera, and have been tested on IC 410 only.
- Hydrogen colour is a fixed, measured colour, not taken from each data set.
- Without flats dust shadows stay, and very faint outer glow may be lost.

## 📚 Credits

Object data comes from OpenNGC by Mattia Verga and contributors, licensed CC-BY-SA-4.0. See [engine/data/README.md](engine/data/README.md).

## 🔁 After changing the code

    python tests/same_pictures.py output

renders every target from its stacks again and reports pictures that no longer match the approved ones in `pictures/`.
