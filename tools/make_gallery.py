"""Builds docs/images/gallery.jpg: one source image and what several OnnxFX effects make of it.

Every tile is produced by bench_effect.exe, i.e. the plug-in's own runtime, pre- and post-processing
(what the host would show), not by a Python re-implementation.

  python tools/make_gallery.py <source image> [out.jpg]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_path = sys.argv[1]
out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "docs", "images", "gallery.jpg")
bundle = os.path.join(root, "build", "bundle", "OnnxFX.ofx.bundle", "Contents")

# (label, effect folder, variant or class index or None)
TILES = [
    ("Source", None, None),
    ("Depth", "depth", None),
    ("Line Art (Bold)", "lineart", 1),
    ("Style (Candy)", "style", 1),
    ("Edges", "edges", None),
    ("Line Art (Fine)", "lineart", 0),
    ("Sky Matte", "sky", None),
    ("Style (Mosaic)", "style", 0),
]
TILE_W = 480

src = Image.open(src_path).convert("RGB")
src = src.resize((TILE_W, round(src.height * TILE_W / src.width)), Image.LANCZOS)
w, h = src.size
tiles = []
with tempfile.TemporaryDirectory() as tmp:
    rgba = np.concatenate([np.asarray(src, np.float32) / 255, np.ones((h, w, 1), np.float32)], axis=2)
    rgba.tofile(os.path.join(tmp, "in.f32"))
    for label, effect, choice in TILES:
        if effect is None:
            tiles.append((label, src))
            continue
        out = os.path.join(tmp, "out.f32")
        cmd = [os.path.join(root, "build", "Release", "bench_effect.exe"),
               "--dir", os.path.join(bundle, "Win64"),
               "--effect", os.path.join(bundle, "Resources", "effects", effect),
               "--ep", "dml", "--image", os.path.join(tmp, "in.f32"), "--w", str(w), "--h", str(h),
               "--iters", "1", "--out-rgba", out]
        if choice is not None:
            cmd += ["--class", str(choice)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        img = np.fromfile(out, np.float32).reshape(h, w, 4)[..., :3]
        tiles.append((label, Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))))

cols, gap, label_h = 4, 8, 34
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * (h + label_h) + (rows - 1) * gap), (13, 17, 23))
draw = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("segoeui.ttf", 20)
except OSError:
    font = ImageFont.load_default()
for i, (label, img) in enumerate(tiles):
    x, y = (i % cols) * (w + gap), (i // cols) * (h + label_h + gap)
    draw.text((x + 4, y + 4), label, fill=(230, 237, 243), font=font)
    sheet.paste(img, (x, y + label_h))
sheet.save(out_path, quality=85, optimize=True)
print("wrote", out_path, sheet.size)
