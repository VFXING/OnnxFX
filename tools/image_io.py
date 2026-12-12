"""Convert images to/from the raw float32 buffers used by bench_effect.

  python image_io.py to-raw  <image> <out.f32> [width]   -> prints "W H"
  python image_io.py to-png  <depth.f32> <W> <H> <out.png>
"""
import sys

import numpy as np
from PIL import Image

if sys.argv[1] == "to-raw":
    img = Image.open(sys.argv[2]).convert("RGBA")
    if len(sys.argv) > 4:
        w = int(sys.argv[4])
        img = img.resize((w, round(img.height * w / img.width)), Image.BILINEAR)
    (np.asarray(img, dtype=np.float32) / 255.0).tofile(sys.argv[3])
    print(img.width, img.height)
elif sys.argv[1] == "to-png":
    w, h = int(sys.argv[3]), int(sys.argv[4])
    d = np.fromfile(sys.argv[2], dtype=np.float32).reshape(h, w)
    Image.fromarray((np.clip(d, 0, 1) * 255).astype(np.uint8)).save(sys.argv[5])
