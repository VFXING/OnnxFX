"""Builds docs/images/hero.jpg: a source image next to its OnnxFX depth map.

The depth map is produced by bench_depth.exe, i.e. the same runtime path, pre- and post-processing
as the plug-in, not by a Python re-implementation.

  python tools/make_hero.py <source image> [out.jpg or out.png]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_path = sys.argv[1]
out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "docs", "images", "hero.jpg")
bundle = os.path.join(root, "build", "bundle", "OnnxFX.ofx.bundle", "Contents")

src = Image.open(src_path).convert("RGB")
src = src.resize((1280, round(src.height * 1280 / src.width)), Image.LANCZOS)
w, h = src.size
with tempfile.TemporaryDirectory() as tmp:
    rgba = np.concatenate([np.asarray(src, np.float32) / 255, np.ones((h, w, 1), np.float32)], axis=2)
    rgba.tofile(os.path.join(tmp, "in.f32"))
    subprocess.run([os.path.join(root, "build", "Release", "bench_depth.exe"),
                    "--dir", os.path.join(bundle, "Win64"),
                    "--model", os.path.join(bundle, "Resources", "depth_v2_small_fp16.onnx"),
                    "--ep", "dml", "--image", os.path.join(tmp, "in.f32"), "--w", str(w), "--h", str(h),
                    "--static", "1", "--iters", "1", "--out", os.path.join(tmp, "depth.f32")], check=True)
    depth = np.fromfile(os.path.join(tmp, "depth.f32"), np.float32).reshape(h, w)
depth_img = Image.fromarray((np.clip(depth, 0, 1) * 255).astype(np.uint8)).convert("RGB")

gap, label_h = 16, 40
hero = Image.new("RGB", (w * 2 + gap, h + label_h), (13, 17, 23))
hero.paste(src, (0, label_h))
hero.paste(depth_img, (w + gap, label_h))
draw = ImageDraw.Draw(hero)
try:
    font = ImageFont.truetype("segoeui.ttf", 22)
except OSError:
    font = ImageFont.load_default()
draw.text((4, 6), "Source", fill=(230, 237, 243), font=font)
draw.text((w + gap + 4, 6), "OnnxFX Depth (Depth Anything V2 Small, GPU)", fill=(230, 237, 243), font=font)
hero.save(out_path, quality=88, optimize=True) if out_path.lower().endswith(".jpg") else hero.save(out_path, optimize=True)
print("wrote", out_path, hero.size)
