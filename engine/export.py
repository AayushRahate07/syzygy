"""16-bit TIFF, 16-bit PNG and JPG, all tagged sRGB."""
import struct
import zlib

import numpy as np
from PIL import Image, ImageCms


def save_images(a, out):
    """`out` is the path without extension. Existing files are never overwritten."""
    u = np.ascontiguousarray((a * 65535 + .5).astype("<u2"))
    H, W, _ = u.shape
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

    # 16-bit TIFF, uncompressed
    data = u.tobytes()
    n = 11
    bps = 8 + 2 + n * 12 + 4
    ip = bps + 14
    start = ip + len(icc) + (len(icc) & 1)
    tags = [(256, 4, 1, W), (257, 4, 1, H), (258, 3, 3, bps), (259, 3, 1, 1), (262, 3, 1, 2),
            (273, 4, 1, start), (277, 3, 1, 3), (278, 4, 1, H), (279, 4, 1, len(data)),
            (284, 3, 1, 1), (34675, 7, len(icc), ip)]
    with open(out + "_16bit.tif", "xb") as f:
        f.write(struct.pack("<2sHIH", b"II", 42, 8, n))
        for t in tags:
            f.write(struct.pack("<HHII", *t))
        f.write(struct.pack("<I", 0) + struct.pack("<3H", 16, 16, 16) + b"\0" * 8)
        f.write(icc + b"\0" * (len(icc) & 1) + data)

    # 16-bit PNG
    b = u.astype(">u2").view("u1").reshape(H, W * 6)
    raw = np.empty((H, 1 + W * 6), "u1")
    raw[:, 0] = 2
    raw[0, 1:] = b[0]
    raw[1:, 1:] = b[1:] - b[:-1]

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    with open(out + "_16bit.png", "xb") as f:
        f.write(b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 16, 2, 0, 0, 0))
                + chunk(b"iCCP", b"sRGB\0\0" + zlib.compress(icc))
                + chunk(b"IDAT", zlib.compress(raw.tobytes(), 4)) + chunk(b"IEND", b""))

    Image.fromarray((a * 255 + .5).astype("u1")).save(
        out + ".jpg", quality=97, subsampling=0, icc_profile=icc)
