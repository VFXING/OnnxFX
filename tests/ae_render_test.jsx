// Renders every OnnxFX effect (and each of its popup choices) in After Effects, without the mouse.
//
//   "C:\Program Files\Adobe\Adobe After Effects 2027\Support Files\AfterFX.exe" -r E:\OnnxFX\tests\ae_render_test.jsx
//
// Options (environment variables): ONNXFX_AE_BPC = 8 (default), 16 or 32 bits per channel;
// ONNXFX_AE_ONLY = effect names to test, comma-separated; ONNXFX_AE_CUSTOM = 1 adds the Custom slots.
// Needs Edit > Settings > Scripting & Expressions > "Allow Scripts to Write Files and Access Network".
// Reads the clip from %ONNXFX_AE_CLIP% (required) and the output folder from %ONNXFX_AE_OUT%, makes a
// 1920x1080 comp per case, renders 3 frames through the render queue with the default output module
// (H.264 .mp4 in After Effects 2027), writes report.txt in the output folder and quits After Effects
// without saving. Look at the files, or compare them with a script.
// If After Effects was force-closed before, it first asks about Safe Mode: choose Continue.
// Start it only when After Effects is closed: given to a running After Effects, "-r" runs the script
// in that session, where it would replace the open project and quit. It refuses to run when the open
// project has anything in it or unsaved changes, or when ONNXFX_AE_CLIP is not set in its environment
// (a running session does not see the variables of the shell that started AfterFX.exe -r).
(function () {
    if (!$.getenv("ONNXFX_AE_CLIP") || app.project.numItems > 0 || app.project.dirty) {
        alert("OnnxFX test script: not run. Close After Effects and start it from a shell with ONNXFX_AE_CLIP set " +
              "(see tests/ae_render_test.jsx). Your project was not touched.");
        return;
    }
    var clipPath = $.getenv("ONNXFX_AE_CLIP");
    var outDir = new Folder($.getenv("ONNXFX_AE_OUT") || Folder.temp.fsName + "/OnnxFX/ae_test");
    var quit = $.getenv("ONNXFX_AE_KEEP_OPEN") !== "1";
    if (!outDir.exists) outDir.create();
    // Each line goes to report.txt at once, so a failure shows how far the script got.
    var reportFile = new File(outDir.fsName + "/report.txt");
    reportFile.encoding = "UTF-8";
    reportFile.open("w");
    function say(s) { reportFile.writeln(String(s)); }
    function errText(e) {
        try { return (e && e.message ? e.message : String(e)) + (e && e.line ? " (line " + e.line + ")" : ""); } catch (x) { return "unknown error"; }
    }
    var step = "start";

    // [effect match name, popup property name or null, popup choice (1-based) or null,
    //  "mask": cut a hole first, "track": box the runner in the test clip on layer frame 0]
    var cases = [
        ["OnnxFX Depth", null, null],
        ["OnnxFX Person Matte", null, null],
        ["OnnxFX Selfie Parts", "Class", 2],
        ["OnnxFX Line Art", "Style", 1],
        ["OnnxFX Line Art", "Style", 2],
        ["OnnxFX Object Matte", null, null],
        ["OnnxFX Style", "Style", 1],
        ["OnnxFX Style", "Style", 2],
        ["OnnxFX Style", "Style", 3],
        ["OnnxFX Style", "Style", 4],
        ["OnnxFX Style", "Style", 5],
        ["OnnxFX Edges", null, null],
        ["OnnxFX Sky Matte", null, null],
        ["OnnxFX Upscale", "Enlarged by", 1],
        ["OnnxFX Upscale", "Enlarged by", 2],
        ["OnnxFX Remove", null, null, "mask"],
        ["OnnxFX Track Matte", "Output", 1, "track"]
    ];
    // ONNXFX_AE_ONLY: a comma-separated list of effect names to keep (e.g. "OnnxFX Person Matte,OnnxFX Style").
    var only = $.getenv("ONNXFX_AE_ONLY");
    if (only) {
        var keep = [];
        for (var k = 0; k < cases.length; k++) if (("," + only + ",").indexOf("," + cases[k][0] + ",") >= 0) keep.push(cases[k]);
        cases = keep;
    }
    // With ONNXFX_AE_CUSTOM=1, also the Custom slots (give them models with "adobe_slot" first).
    if ($.getenv("ONNXFX_AE_CUSTOM") === "1")
        cases = cases.concat([["OnnxFX Custom 1", null, null], ["OnnxFX Custom 2", "Class / style", 1],
                              ["OnnxFX Custom 2", "Class / style", 2], ["OnnxFX Custom 3", null, null]]);

    app.beginSuppressDialogs();
    try {
        step = "new project"; say(step);
        app.newProject();
        var bpc = parseInt($.getenv("ONNXFX_AE_BPC") || "8", 10);  // 8, 16 or 32 bits per channel
        app.project.bitsPerChannel = bpc;
        say("project: " + app.project.bitsPerChannel + " bits per channel");
        step = "import " + clipPath; say(step);
        var footage = app.project.importFile(new ImportOptions(new File(clipPath)));
        say("clip: " + clipPath + " " + footage.width + "x" + footage.height);
        var rq = app.project.renderQueue;
        var items = [];
        for (var i = 0; i < cases.length; i++) {
            var c = cases[i];
            step = "set up " + c[0] + (c[2] ? " #" + c[2] : "");
            var tag = c[0].replace(/^OnnxFX /, "").replace(/ /g, "_") + (c[2] ? "_" + c[2] : "");
            var comp = app.project.items.addComp(tag, 1920, 1080, 1, 3 / footage.frameRate, footage.frameRate);
            var layer = comp.layers.add(footage);
            layer.startTime = -5;  // frames from 5 s in
            if (!layer.Effects.canAddProperty(c[0])) { say("FAIL " + tag + ": effect not installed"); continue; }
            if (c[3] === "mask") {  // a feathered Subtract mask around the runner in the test clip (x 740-1310)
                var mk = layer.Masks.addProperty("Mask");
                var shp = new Shape();
                shp.vertices = [[740, 100], [1310, 100], [1310, 1080], [740, 1080]];
                shp.closed = true;
                mk.property("Mask Path").setValue(shp);
                mk.maskMode = MaskMode.SUBTRACT;
                mk.property("Mask Feather").setValue([12, 12]);
            }
            var fx = layer.Effects.addProperty(c[0]);
            if (c[1]) {
                var p = fx.property(c[1]);
                if (!p) { say("FAIL " + tag + ": no \"" + c[1] + "\" popup"); continue; }
                try { p.setValue(c[2]); }
                catch (rangeErr) {  // e.g. an empty Custom slot or a model with fewer looks
                    say("skip " + tag + ": the popup has no choice " + c[2]);
                    comp.remove();
                    continue;
                }
            }
            if (c[3] === "track") {  // the comp starts 5 s in: its first render tracks layer frames 0 to ~150
                fx.property("Box top left").setValue([760, 60]);
                fx.property("Box bottom right").setValue([1350, 1080]);
                fx.property("Key frame").setValue(0);
            }
            var item = rq.items.add(comp);
            var om = item.outputModule(1);
            om.file = new File(outDir.fsName + "/" + tag);  // the output module adds the extension
            items.push([item, tag]);
        }
        step = "render";
        say("rendering " + items.length + " comps");
        var t0 = new Date().getTime();
        rq.render();
        say("render queue: " + ((new Date().getTime() - t0) / 1000).toFixed(1) + " s for " + items.length + " comps");
        for (var j = 0; j < items.length; j++) {
            var st = items[j][0].status;
            say((st === RQItemStatus.DONE ? "ok   " : "FAIL ") + items[j][1] + " status " + st);
        }
    } catch (e) {
        say("FAIL at step \"" + step + "\": " + errText(e));
    }
    app.endSuppressDialogs(false);
    reportFile.close();
    if (quit) {
        app.project.close(CloseOptions.DO_NOT_SAVE_CHANGES);
        app.quit();
    }
})();
