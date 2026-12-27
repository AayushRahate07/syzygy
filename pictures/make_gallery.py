"""Builds pictures/gallery/gallery.jpg: twelve equal square tiles, 4 across and 3 down, each with its name.

    python pictures/make_gallery.py
Tiles come from the square thumbnails in pictures/gallery/ (centre crops of the pictures in pictures/).
"""
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
TILE, BAR, GAP, COLS = 400, 50, 18, 4
BACK, BAR_COLOUR, TEXT = (26, 20, 16), (44, 34, 26), (246, 231, 206)      # warm dark brown, cream text
ITEMS = [("M101", "M101"), ("M13", "M13"), ("M27", "M27"), ("M51", "M51"),
         ("M63", "M63"), ("NGC 6823", "NGC6823"), ("NGC 6888", "NGC6888"), ("Trifid", "Trifid"),
         ("NGC 7380 · Wizard Nebula", "NGC7380"), ("Comet Nishimura (C/2023 P1)", "Nishimura"),
         ("Tadpole Nebula · natural", "TadpoleNatural"), ("Tadpole Nebula · Hubble style", "TadpoleHubble")]


def font(size):
    for name in ("arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    rows = (len(ITEMS) + COLS - 1) // COLS
    W = COLS * TILE + (COLS + 1) * GAP
    H = rows * (TILE + BAR) + (rows + 1) * GAP
    out = Image.new("RGB", (W, H), BACK)
    draw = ImageDraw.Draw(out)
    f = font(24)
    for i, (label, file) in enumerate(ITEMS):
        x = GAP + (i % COLS) * (TILE + GAP)
        y = GAP + (i // COLS) * (TILE + BAR + GAP)
        tile = Image.open(os.path.join(HERE, "gallery", file + ".jpg")).convert("RGB").resize((TILE, TILE), Image.LANCZOS)
        out.paste(tile, (x, y))
        draw.rectangle([x, y + TILE, x + TILE - 1, y + TILE + BAR - 1], fill=BAR_COLOUR)
        draw.text((x + TILE / 2, y + TILE + BAR / 2), label, fill=TEXT, font=f, anchor="mm")
    out.save(os.path.join(HERE, "gallery", "gallery.jpg"), quality=92, subsampling=0)
    print("saved", out.size)


if __name__ == "__main__":
    main()
