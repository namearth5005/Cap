import argparse
import os
import sys

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:
    print("mediapipe not installed; run: pip install mediapipe opencv-python-headless numpy")
    sys.exit(1)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")


def build_landmarker():
    base = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=base, num_faces=1, output_face_blendshapes=False)
    return mp_vision.FaceLandmarker.create_from_options(opts)

LEFT_IRIS = [469, 470, 471, 472]
RIGHT_IRIS = [474, 475, 476, 477]
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473
LEFT_EYE_CORNERS = (33, 133)
RIGHT_EYE_CORNERS = (362, 263)
LEFT_EYE_LIDS = (159, 145)
RIGHT_EYE_LIDS = (386, 374)
LEFT_EYE_RING = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE_RING = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]


def to_px(landmark, w, h):
    return np.array([landmark.x * w, landmark.y * h], dtype=np.float32)


def eye_geometry(landmarks, corners, lids, iris_center_idx, w, h):
    outer = to_px(landmarks[corners[0]], w, h)
    inner = to_px(landmarks[corners[1]], w, h)
    upper = to_px(landmarks[lids[0]], w, h)
    lower = to_px(landmarks[lids[1]], w, h)
    iris = to_px(landmarks[iris_center_idx], w, h)

    eye_center = (outer + inner + upper + lower) / 4.0
    eye_width = np.linalg.norm(inner - outer)
    eye_height = np.linalg.norm(upper - lower)
    iris_radius = max(eye_width * 0.18, 3.0)

    norm_offset = np.array([
        (iris[0] - eye_center[0]) / (eye_width / 2.0 + 1e-6),
        (iris[1] - eye_center[1]) / (eye_height / 2.0 + 1e-6),
    ])
    return {
        "iris": iris,
        "eye_center": eye_center,
        "iris_radius": iris_radius,
        "norm_offset": norm_offset,
    }


def redirect_eye(img, geo, strength, target=(0.0, 0.0)):
    iris = geo["iris"]
    eye_center = geo["eye_center"]
    radius = geo["iris_radius"]

    target_px = eye_center.copy()
    desired = iris + (target_px - iris) * strength
    shift = desired - iris
    if np.linalg.norm(shift) < 0.4:
        return img, 0.0

    r = int(np.ceil(radius * 1.8))
    cx, cy = int(round(iris[0])), int(round(iris[1]))
    x0, y0 = max(cx - r, 0), max(cy - r, 0)
    x1, y1 = min(cx + r, img.shape[1]), min(cy + r, img.shape[0])
    if x1 - x0 < 4 or y1 - y0 < 4:
        return img, 0.0

    patch = img[y0:y1, x0:x1].copy()
    mask = np.zeros(patch.shape[:2], dtype=np.uint8)
    local_center = (int(round(iris[0])) - x0, int(round(iris[1])) - y0)
    cv2.circle(mask, local_center, int(round(radius)), 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), radius * 0.25)

    dst_center = (
        int(round(local_center[0] + shift[0])) + x0,
        int(round(local_center[1] + shift[1])) + y0,
    )
    dst_center = (
        int(np.clip(dst_center[0], r, img.shape[1] - r)),
        int(np.clip(dst_center[1], r, img.shape[0] - r)),
    )
    try:
        blended = cv2.seamlessClone(patch, img, mask, dst_center, cv2.NORMAL_CLONE)
        return blended, float(np.linalg.norm(shift))
    except cv2.error:
        return img, 0.0


def push_eye(img, geo, offset_px):
    iris = geo["iris"]
    radius = geo["iris_radius"]
    r = int(np.ceil(radius * 1.8))
    cx, cy = int(round(iris[0])), int(round(iris[1]))
    if cx - r < 0 or cy - r < 0 or cx + r >= img.shape[1] or cy + r >= img.shape[0]:
        return img
    patch = img[cy - r:cy + r, cx - r:cx + r].copy()
    mask = np.zeros(patch.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (r, r), int(round(radius)), 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), radius * 0.25)
    dst = (int(np.clip(cx + offset_px[0], r, img.shape[1] - r)),
           int(np.clip(cy + offset_px[1], r, img.shape[0] - r)))
    try:
        return cv2.seamlessClone(patch, img, mask, dst, cv2.NORMAL_CLONE)
    except cv2.error:
        return img


def annotate(img, geo, color):
    cv2.circle(img, tuple(geo["iris"].astype(int)), int(geo["iris_radius"]), color, 1)
    cv2.drawMarker(img, tuple(geo["eye_center"].astype(int)), (0, 255, 255),
                   cv2.MARKER_CROSS, 8, 1)


def detect_eyes(img):
    h, w = img.shape[:2]
    landmarker = build_landmarker()
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    res = landmarker.detect(mp_image)
    landmarker.close()
    if not res.face_landmarks:
        return None
    lm = res.face_landmarks[0]
    left = eye_geometry(lm, LEFT_EYE_CORNERS, LEFT_EYE_LIDS, LEFT_IRIS_CENTER, w, h)
    right = eye_geometry(lm, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS, RIGHT_IRIS_CENTER, w, h)
    return left, right


def process_image(path, out_dir, strength, simulate_away=None):
    img = cv2.imread(path)
    if img is None:
        print(f"  could not read {path}")
        return None
    h, w = img.shape[:2]
    eyes = detect_eyes(img)
    if eyes is None:
        print(f"  no face detected in {os.path.basename(path)}")
        return None
    left, right = eyes

    before = img
    if simulate_away is not None:
        away = img.copy()
        away = push_eye(away, left, simulate_away)
        away = push_eye(away, right, simulate_away)
        before = away
        eyes = detect_eyes(before)
        if eyes is None:
            eyes = (left, right)
        left, right = eyes

    corrected = before.copy()
    corrected, sl = redirect_eye(corrected, left, strength)
    corrected, sr = redirect_eye(corrected, right, strength)

    annotated = before.copy()
    annotate(annotated, left, (0, 255, 0))
    annotate(annotated, right, (255, 0, 0))

    base = os.path.splitext(os.path.basename(path))[0]
    gap = np.full((h, 8, 3), 255, dtype=np.uint8)
    side = np.hstack([before, gap, corrected])
    cv2.imwrite(os.path.join(out_dir, f"{base}_compare.jpg"), side)
    cv2.imwrite(os.path.join(out_dir, f"{base}_landmarks.jpg"), annotated)

    return {
        "file": os.path.basename(path),
        "left_offset": left["norm_offset"],
        "right_offset": right["norm_offset"],
        "shift_px": (sl, sr),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="output")
    ap.add_argument("--strength", type=float, default=0.8)
    ap.add_argument("--simulate-away", type=float, default=None,
                    help="px to push iris off-camera before correcting, for demo")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sim = None
    if args.simulate_away is not None:
        sim = (args.simulate_away, args.simulate_away * 0.5)

    print(f"strength={args.strength} simulate_away={args.simulate_away}\n")
    for path in args.inputs:
        print(f"processing {os.path.basename(path)}")
        r = process_image(path, args.out, args.strength, simulate_away=sim)
        if r is None:
            continue
        lo, ro = r["left_offset"], r["right_offset"]
        print(f"  gaze offset L=({lo[0]:+.2f},{lo[1]:+.2f}) "
              f"R=({ro[0]:+.2f},{ro[1]:+.2f})  "
              f"iris shift L={r['shift_px'][0]:.1f}px R={r['shift_px'][1]:.1f}px")
    print(f"\nwrote results to {args.out}/")


if __name__ == "__main__":
    main()
