# Gaze Correction / Eye Contact — Spike

A standalone proof-of-concept that evaluates open-source gaze-correction
("eye contact") techniques for an opt-in, post-recording pass over Cap's
camera track. This directory is **not** part of the Cargo/Turbo build; it
exists only to validate feasibility and quality before committing to a Rust
integration.

## What this spike answers

1. Can we detect eyes/iris and redirect gaze with open-source tooling? **Yes.**
2. Is warp-based redirection good enough for an MVP? **Yes for small/medium
   corrections; artifact-free at the shifts seen on real faces.**
3. Where does this slot into Cap? **A post-recording pass over `camera.mp4`,
   toggled by a setting — mirroring how captions (Whisper) already work.**

## The POC

`gaze_poc.py` runs the full pipeline on still images:

```
image → MediaPipe FaceLandmarker (478 landmarks incl. iris)
      → per-eye gaze-offset estimation
      → iris-recentering warp (OpenCV seamlessClone)
      → before/after comparison output
```

### Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# model bundle (3.7 MB), not committed:
curl -sL -o face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

# correct real faces
.venv/bin/python gaze_poc.py face1.jpg face2.jpg --strength 0.85

# demo: push gaze off-camera, then correct it back
.venv/bin/python gaze_poc.py face1.jpg --strength 0.95 --simulate-away 9 --out output_demo
```

Outputs `*_compare.jpg` (before | after) and `*_landmarks.jpg` (detected
iris/eye-center overlay) into `--out`.

### Results observed

- Iris/eye-center detection is accurate and stable on frontal faces.
- `seamlessClone` of the recentred iris disk produces a natural result with
  no visible smearing/ghosting at the 4–9 px shifts these faces required.
- The `--simulate-away` demo clearly pulls a down/side gaze back to camera.

### Known limitations (important for productization)

- **Warp ≠ neural.** This geometric warp recenters the iris; it does not
  re-render eyelids/specular highlights the way NVIDIA Maxine or a trained
  redirection net does. It degrades on large head/gaze angles and extreme
  corrections.
- **"Camera" target needs calibration.** We use the geometric eye-center as
  the look-at target; the iris naturally sits slightly high, so the target
  should be calibrated rather than assumed to be the centroid.
- **Temporal stability.** Stills only here. Video needs landmark smoothing
  across frames to avoid per-frame jitter; MediaPipe's video/stream mode plus
  an EMA on landmarks handles this.
- **Blink/occlusion handling.** Skip correction when eye-aspect-ratio is low.

## Research summary (open-source landscape, 2026)

| Tool | Role | Notes |
|---|---|---|
| **MediaPipe FaceLandmarker / Iris** | detection front-end | Used here. Fast, robust, runnable natively. Not correction by itself. |
| **eye-contact-cnn** (Zhang et al., arXiv:1906.05378) | redirection | Closest open net to the goal; TF1.x — needs ONNX export to run in Rust. |
| **RTGaze** (arXiv:2511.11289, Nov 2025) | redirection | 3D-aware, ~0.06 s/img, quality frontier; GPU-heavy, brand-new. |
| **L2CS-Net / OpenVINO Gaze** | estimation only | Decide *whether/how much* to correct, not the correction itself. |
| **NVIDIA Maxine Eye Contact** | redirection | Best quality, **not** open source, NVIDIA-GPU only. |

**Recommended MVP pipeline:** MediaPipe detection → geometric warp (this
spike) as the baseline, with an ONNX redirection model (eye-contact-cnn
lineage, later RTGaze) as a quality upgrade behind the same interface.

## Production integration plan (Rust, in-tree)

The desktop app already runs local native ML inference (`whisper_rs` for
captions in `apps/desktop/src-tauri/src/captions.rs`, with a user-downloaded
model file). Gaze correction follows the same shape — **no Python sidecar in
the shipped app.**

Integration points identified in the codebase:

- **Input:** camera is recorded to its own file — `content/camera.mp4` (or
  per-segment `segment-N/camera.mp4`), resolved via
  `RecordingMeta::camera_path()` (`crates/project/src/meta.rs`).
- **New crate:** `crates/gaze-correction` exposing
  `process_camera_video(input, output, config)`: decode (reuse
  `crates/video-decode` ffmpeg path) → detect → redirect → re-encode
  (`crates/export`/`enc-ffmpeg`). Inference via the `ort` (ONNX Runtime) crate;
  models downloaded/stored like the Whisper model.
- **Config:** add an opt-in `eye_contact` field to the `Camera` config
  (`crates/project/src/configuration.rs`) and/or recording settings, defaulting
  off, so it is a user-controllable toggle.
- **Trigger:** a Tauri command (`tauri_specta`) that runs the pass after
  recording completes when the toggle is on, producing a corrected camera
  track that the editor/export then composites — non-destructive to the
  original.

**Why not Rust here:** this sandbox lacks the system ffmpeg/libav libraries and
cannot fetch Cap's git-pinned `ffmpeg-next`/`cidre` dependencies, so the Rust
media graph can't be compiled or verified in-container. The Rust integration is
designed to be built in a normal dev environment.

## Files

- `gaze_poc.py` — the runnable evaluation harness.
- `requirements.txt` — pinned Python deps.
- `.gitignore` — excludes venv, model bundle, sample inputs, and outputs.
