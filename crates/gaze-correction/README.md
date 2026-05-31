# cap-gaze-correction

Opt-in eye-contact ("gaze") correction applied as a post-recording pass over
the camera track. This crate holds the platform-agnostic pipeline; the desktop
app drives it from a Tauri command after a recording finishes.

## Pipeline

```
RgbFrame ──▶ FaceDetector ──▶ [FaceLandmarks] ──▶ GazeRedirector ──▶ RgbFrame
```

- `FaceDetector` — produces per-face eye/iris landmarks for a frame.
- `GazeRedirector` — rewrites the frame so the eyes look toward the camera.
- `GazeCorrector` — bundles a detector + the redirector chosen by
  `EyeContactConfig` and exposes `correct_frame`.

Configuration (`enabled`, `strength`, `model`) lives in
`cap_project::EyeContactConfig` so it is shared with the desktop settings store
and the generated TypeScript bindings.

## What is implemented

- **`warp::WarpRedirector`** — a fully implemented, unit-tested geometric
  baseline. It recenters the iris disk toward the eye centre using an
  inverse-mapped, feathered, bilinear-sampled blend (a pure-Rust port of the
  Python spike in `experiments/gaze-correction`). No external image deps.

## Seams left for follow-up

- **Detection backend.** `onnx::FaceLandmarkDetector` (behind the `onnx`
  feature) is the seam for a MediaPipe-style 478-landmark model run through
  `ort`. It currently returns `GazeError::NotImplemented` until the model is
  wired and downloaded via the same flow as the Whisper caption model.
- **Neural redirection.** `EyeContactModel::Onnx` is routed to the warp
  baseline today; a trained redirector (eye-contact-cnn lineage, later RTGaze)
  slots in behind `GazeRedirector` without touching call sites.
- **Video transcode.** The desktop command owns decode/encode of
  `content/camera.mp4`; this crate operates per `RgbFrame` so it stays free of
  ffmpeg/codec dependencies.
- **Temporal smoothing & blink skip** for video stability.

## Features

- `onnx` — gates the ONNX detection/redirection backend module
  (`onnx::FaceLandmarkDetector`). The `ort` + `ndarray` dependencies are added
  here when the model integration lands; today the module is a typed stub.

## Tests

```bash
cargo test -p cap-gaze-correction
```
