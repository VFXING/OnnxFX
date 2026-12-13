"""Compatibility sweep: download public ONNX vision models, draft a manifest for each with
tools/inspect_model.py (no hand edits), and run it through the plug-in's code path (bench_effect.exe)
on the CPU and on DirectML. Tells how many models work as downloaded, and why the others do not.

    python tests/model_sweep.py --image frame.f32 --w 1920 --h 1080 [--only name,name] [--ep cpu,dml]

frame.f32: RGBA float32, interleaved, top row first. Downloads go to build/sweep/<name>/ (not
committed); outputs to build/sweep/<name>/out_<ep>.f32. Each model is pinned to a commit.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

root = pathlib.Path(__file__).resolve().parent.parent
work = root / "build" / "sweep"
bench = root / "build" / "Release" / "bench_effect.exe"
dlls = root / "build" / "bundle" / "OnnxFX.ofx.bundle" / "Contents" / "Win64"
inspect = root / "tools" / "inspect_model.py"

HF = "https://huggingface.co/{repo}/resolve/{rev}/{path}"
# name, Hugging Face repo, commit, file, licence, what it does[, tools/prepare_model.py steps applied first]
MODELS = [
    ("modnet", "Xenova/modnet", "fa2fa546052fba4c08921230a26cc69a333fca12", "onnx/model.onnx", "Apache-2.0", "portrait matte"),
    ("modnet-fp16", "Xenova/modnet", "fa2fa546052fba4c08921230a26cc69a333fca12", "onnx/model_fp16.onnx", "Apache-2.0", "portrait matte"),
    ("modnet-uint8", "Xenova/modnet", "fa2fa546052fba4c08921230a26cc69a333fca12", "onnx/model_uint8.onnx", "Apache-2.0", "portrait matte, quantised"),
    ("midas-small", "Heliosoph/midas-small-onnx", "f3a5a5e4c852c7bfac10517767e5b0636cb42b92", "midas_v21_small_256.onnx", "MIT", "depth"),
    ("fcn-resnet50", "onnxmodelzoo/fcn-resnet50-12", "f2d2cd188853be0c07d4c11851279a6bd41e94b1", "fcn-resnet50-12.onnx", "Apache-2.0", "21-class segmentation"),
    ("deeplab-coral-uint8", "ketiswp/google-coral-DeepLabV3-MobileNetV2-1.0-PascalVOC-uint8-onnx",
     "f631fa592041ca3c2537d4074caf9dfe7618b64c", "model.onnx", "Apache-2.0", "21-class segmentation, uint8"),
    ("deeplab-257-int8", "anan19990108/deeplabv3-257-int8", "d2443940d14b59b548a918acf06a8867a5ee8b44", "onnx/model.onnx", "Apache-2.0",
     "21-class segmentation, int8"),
    ("deeplab-coral-float", "ketiswp/google-coral-DeepLabV3-MobileNetV2-1.0-PascalVOC-uint8-onnx",
     "f631fa592041ca3c2537d4074caf9dfe7618b64c", "model.onnx", "Apache-2.0", "the same, repaired with prepare_model float", "float"),
    ("deeplab-257-float", "anan19990108/deeplabv3-257-int8", "d2443940d14b59b548a918acf06a8867a5ee8b44", "onnx/model.onnx", "Apache-2.0",
     "the same, repaired with prepare_model float", "float"),
    ("face-parsing-bisenet", "mlboydaisuke/BiSeNet-Face-Parsing-OpenVINO", "d4d2a677715e850913a01a129c69f36578bf2281", "faceparsing.onnx", "MIT",
     "19-class face parts"),
    ("face-parsing-r18", "jbrownkramer/face-parsing", "4be031c61a22e801ab389ab9ccf954781772fd42", "resnet18.onnx", "MIT", "19-class face parts"),
    ("dpt-swin2-tiny", "julienkay/sentis-MiDaS", "3186add7635419f19189ce96a7c9b6280b9a1aed", "onnx/dpt_swin2_tiny_256.onnx", "MIT", "depth"),
    ("dpt-levit", "julienkay/sentis-MiDaS", "3186add7635419f19189ce96a7c9b6280b9a1aed", "onnx/dpt_levit_224.onnx", "MIT", "depth"),
]


def fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def last_line(text, word):
    lines = [l for l in text.splitlines() if word in l]
    return lines[-1].strip() if lines else text.strip().splitlines()[-1] if text.strip() else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--w", type=int, required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--ep", default="cpu,dml")
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    rows = []
    for name, repo, rev, path, lic, what, *steps in MODELS:
        if only and name not in only:
            continue
        d = work / name
        d.mkdir(parents=True, exist_ok=True)
        src = d / ("download_" + pathlib.Path(path).name)
        try:
            fetch(HF.format(repo=repo, rev=rev, path=path), src)
        except Exception as e:  # noqa: BLE001
            rows.append((name, what, "download", str(e)))
            continue
        if steps:
            fixed = d / "prepared.onnx"
            p = subprocess.run([sys.executable, "-I", str(root / "tools" / "prepare_model.py"), str(src), str(fixed), steps[0]],
                               capture_output=True, text=True)
            if p.returncode != 0:
                rows.append((name, what, "prepare", (p.stdout + p.stderr)[-200:]))
                continue
            src = fixed
        fx = d / "effect"
        p = subprocess.run([sys.executable, "-I", str(inspect), str(src), "--write", str(fx), "--id", name, "--label", name],
                           capture_output=True, text=True)
        draft = p.stdout + p.stderr
        (d / "inspect.txt").write_text(draft, encoding="utf-8")
        if p.returncode != 0 or not (fx / "manifest.json").exists():
            rows.append((name, what, "inspect", last_line(draft, "problem") or draft[-200:]))
            continue
        for ep in a.ep.split(","):
            out = d / f"out_{ep}.f32"
            out.unlink(missing_ok=True)
            t0 = time.time()
            p = subprocess.run([str(bench), "--dir", str(dlls), "--effect", str(fx), "--image", a.image, "--w", str(a.w), "--h", str(a.h),
                                "--iters", "3", "--ep", ep, "--out", str(out)], capture_output=True, text=True, timeout=1800)
            text = p.stdout + p.stderr
            (d / f"bench_{ep}.txt").write_text(text, encoding="utf-8")
            if p.returncode == 0 and out.exists():
                rows.append((name, what, ep + " ok", last_line(text, "RESULT")))
            else:
                rows.append((name, what, ep + " FAIL", last_line(text, "FAIL") or last_line(text, "rror")))
            print(f"{name:22s} {rows[-1][2]:9s} {rows[-1][3][:160]}  ({time.time() - t0:.0f} s)", flush=True)
    (work / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    ok = sum(1 for r in rows if r[2].endswith("ok"))
    print(f"RESULT: {ok} of {len(rows)} runs worked as drafted")


if __name__ == "__main__":
    main()
