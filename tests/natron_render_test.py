# Renders OnnxFX effects in Natron from the command line (an OpenFX host test, no GUI):
#
#   $env:OFX_PLUGIN_PATH = "E:\OnnxFX\build\bundle"
#   $env:ONNXFX_NATRON_SRC = "C:\path\to\photo.jpg"; $env:ONNXFX_NATRON_OUT = "C:\path\to\out"
#   NatronRenderer.exe -t E:\OnnxFX\tests\natron_render_test.py
#   ($env:ONNXFX_CASE = one case; $env:ONNXFX_NATRON_STRAIGHT = "1" for a source with straight alpha, e.g. for remove)
#
# Writes <out>/<case>.tif per case (TIFF: Natron's PNG writer was sometimes corrupt in our runs) and
# prints "CASE <name>: rendered" or the reason it could not. The popup ("class") selects a class or
# a variant; Natron feeds linear light, which the effect's Input colour control handles by default.
import os
import NatronEngine
from NatronEngine import natron

SRC = os.environ.get("ONNXFX_NATRON_SRC", "")
OUT = os.environ.get("ONNXFX_NATRON_OUT", ".").replace("\\", "/") + "/"

ids = sorted(p for p in natron.getPluginIDs() if "onnxfx" in p.lower())
print("ONNXFX PLUGINS: " + ", ".join(ids))

read = app.createNode("fr.inria.openfx.ReadOIIO")
read.getParam("filename").setValue(SRC)
if os.environ.get("ONNXFX_NATRON_STRAIGHT") == "1":  # the file has straight alpha (Natron may assume premultiplied)
    prm = read.getParam("filePremult")
    print("filePremult was %s" % prm.getOption(prm.getValue()))
    prm.setValue(2)
    print("filePremult now %s" % prm.getOption(prm.getValue()))

# (plugin id, popup index or None, case name)
cases = [("com.onnxfx.object-matte", None, "object_matte"),
         ("com.onnxfx.sky-matte", None, "sky_matte"),
         ("com.onnxfx.edges", None, "edges"),
         ("com.onnxfx.line-art", 0, "line_art_fine"),
         ("com.onnxfx.line-art", 1, "line_art_bold"),
         ("com.onnxfx.style", 0, "style_mosaic"),
         ("com.onnxfx.style", 3, "style_udnie"),
         ("com.onnxfx.matte", None, "person_matte"),
         ("com.onnxfx.upscale", 0, "upscale_2x"),
         ("com.onnxfx.upscale", 1, "upscale_4x"),
         # needs a source with a transparent hole (e.g. a PNG with alpha) and effects/remove's model
         ("com.onnxfx.remove", None, "remove")]

# Track Matte: ONNXFX_NATRON_TRACK = "x0,y0,x1,y1,key,first,last,early": the box corners as
# fractions of the frame (y up, as OpenFX normalised positions), the key frame and the frames to write; "early" is rendered first, alone, so
# the tracker has to read the frames before it from the host. The source is an image sequence
# (ONNXFX_NATRON_SRC = "C:/frames/f_###.png").
TRACK = os.environ.get("ONNXFX_NATRON_TRACK", "")
if TRACK and os.environ.get("ONNXFX_CASE") == "track":
    x0, y0, x1, y1, key, first, last, early = [float(v) for v in TRACK.split(",")]
    fx = app.createNode("com.onnxfx.track")
    fx.connectInput(0, read)
    fx.getParam("boxTopLeft").set(x0, y0)
    fx.getParam("boxBottomRight").set(x1, y1)
    fx.getParam("keyFrame").setValue(int(key))
    w = app.createNode("fr.inria.openfx.WriteOIIO")
    w.getParam("filename").setValue(OUT + "track_####.tif")
    w.connectInput(0, fx)
    app.render(w, int(early), int(early))
    app.render(w, int(first), int(last))
    print("CASE track: rendered %d..%d (frame %d first), key frame %d" % (first, last, early, key))
    cases = []

only = os.environ.get("ONNXFX_CASE")
for plugin, choice, name in cases:
    if only and name != only:
        continue
    fx = app.createNode(plugin)
    if fx is None:
        print("CASE %s: could not create %s" % (name, plugin))
        continue
    fx.connectInput(0, read)
    if choice is not None:
        prm = fx.getParam("class")
        if prm is None:
            print("CASE %s: no popup" % name)
            continue
        prm.setValue(choice)
        print("CASE %s: popup = %s" % (name, prm.getOption(choice)))
    w = app.createNode("fr.inria.openfx.WriteOIIO")
    w.getParam("filename").setValue(OUT + name + ".tif")
    w.connectInput(0, fx)
    app.render(w, 1, 1)
    print("CASE %s: rendered" % name)
