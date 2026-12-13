# Contributing

OnnxFX is early, so the most useful contributions right now are:

- **Test reports.** Tell us the host and its version, your GPU and driver, what you did, and attach
  `%TEMP%\OnnxFX\onnxfx.log`. A report from an untested host (Resolve Studio, Fusion, Nuke, Vegas,
  Natron) is valuable even when everything works.
- **Models.** If you have an ONNX vision model with a permissive licence that would make a good effect,
  open an issue with a link and its licence. Run `tools\inspect_model.py` on it first and paste the
  output; if you got it working, a pull request with the manifest (not the model file) and a
  `get_models.ps1` entry is welcome. The weights' licence must allow redistribution: Apache-2.0, MIT,
  BSD or similar, not non-commercial ones.

For code changes, please open an issue first if the change is bigger than a small fix, so we can agree
on the approach before you spend time on it.

## Rules the code follows

- The plug-in must never crash or hang the host. Every failure falls back and is logged.
- Nothing heavy happens while the host scans plug-ins (load and describe actions).
- Never link against a library the host may already have loaded (`onnxruntime.lib`, `DirectML.lib`).
- A change is tested in a real host before it is merged. Say in the pull request which host, version
  and GPU you tested on. A passing build alone is not a test.

## Pull requests

- One topic per pull request.
- Commit messages say what changed and why, in plain words.
- Keep new dependencies out unless they solve a real problem; say why in the pull request.
