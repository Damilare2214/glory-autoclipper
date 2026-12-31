"""Vertical 9:16 cropping: centred, or following the main face shot by shot.

Output keeps the source resolution: crop only, no scaling (1920x1080 -> 606x1080).
Shots come from ffmpeg scene detection; faces from OpenCV's bundled Haar cascade, sampled a few times a second.
Everything is relative to the clip start, so it works on a downloaded piece or on a time range of a local file."""
import json
import os
import re
import statistics
import subprocess

SAMPLE_FPS = 3        # face-detection samples per second
SHOT_THRESHOLD = 0.3  # ffmpeg scene score (0-1) that counts as a cut
MIN_SHOT = 0.5        # seconds; closer cuts are ignored
DEADZONE = 0.15       # a face drifting less than this fraction of the crop width keeps the crop still
PAN_SPEED = 0.5       # max crop movement, in crop-widths per second, when it has to pan
KEY_EVERY = 1.0       # seconds between pan keyframes (the crop moves linearly between them)


def require_opencv():
    try:
        import cv2  # noqa: F401
    except ImportError:
        raise SystemExit("error: subject crop needs OpenCV. Run: pip install opencv-python-headless  "
                         "(or use --crop center)")


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:format=duration", "-of", "json", path],
                       capture_output=True, text=True, check=True)
    d = json.loads(r.stdout)
    return d["streams"][0]["width"], d["streams"][0]["height"], float(d["format"]["duration"])


def crop_size(w, h):
    """Largest 9:16 window that fits, even numbers for yuv420. Normally full height; a source narrower than 9:16 keeps full width."""
    if w * 16 >= h * 9:
        return int(h * 9 / 16) // 2 * 2, h // 2 * 2
    return w // 2 * 2, int(w * 16 / 9) // 2 * 2


def find_shots(path, dur, seek=()):
    """[(start, end)] shots from scene-change detection."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *seek, "-i", path, "-an", "-vf",
                        f"select='gt(scene,{SHOT_THRESHOLD})',showinfo", "-f", "null", "-"],
                       capture_output=True, text=True)
    bounds = [0.0]
    for t in sorted(float(m) for m in re.findall(r"pts_time:([\d.]+)", r.stderr)):
        if t - bounds[-1] >= MIN_SHOT and dur - t >= MIN_SHOT:
            bounds.append(t)
    bounds.append(dur)
    return list(zip(bounds, bounds[1:]))


def _main_face(faces, frame_w):
    """Centre x (0..1) of the subject: the biggest face, nudged towards the middle of the frame."""
    if len(faces) == 0:
        return None
    x, _, w, _ = max(faces, key=lambda f: f[2] * (1 - abs((f[0] + f[2] / 2) / frame_w - 0.5)))
    return (x + w / 2) / frame_w


def face_samples(path, w, h, dur, seek=()):
    """[(t, centre x in source pixels or None)] sampled SAMPLE_FPS times a second."""
    import cv2
    import numpy as np
    sw = 320
    sh = round(h * sw / w)
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", *seek, "-i", path, "-an", "-vf",
                          f"fps={SAMPLE_FPS},scale={sw}:{sh},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
    out = []
    for k in range(len(raw) // (sw * sh)):
        g = np.frombuffer(raw, np.uint8, sw * sh, k * sw * sh).reshape(sh, sw)
        cx = _main_face(cascade.detectMultiScale(g, 1.1, 5, minSize=(24, 24)), sw)
        out.append((k / SAMPLE_FPS, None if cx is None else cx * w))
    return out


def _filter(vals, k, fn):
    return [fn(vals[max(0, i - k // 2): i + k // 2 + 1]) for i in range(len(vals))]


def plan_shot(samples, t0, t1, w, cw):
    """Keyframes [(t, x_left)] for one shot and whether faces were used.
    No face -> centre. Face roughly still -> one fixed position. Face travels far -> a pan whose speed is
    capped, so the crop glides instead of jumping. Single wrong detections are removed by a median filter."""
    pts = [(t, cx) for t, cx in samples if cx is not None]
    if not pts:
        return [(t0, (w - cw) / 2)], False
    ts = [t for t, _ in pts]
    xl = [min(max(c - cw / 2, 0), w - cw) for c in _filter([c for _, c in pts], 5, statistics.median)]
    if max(xl) - min(xl) < DEADZONE * cw:
        return [(t0, statistics.median(xl))], True
    target = _filter(xl, 5, statistics.fmean)
    cur, path = target[0], [(ts[0], target[0])]
    for i in range(1, len(ts)):
        step = PAN_SPEED * cw * (ts[i] - ts[i - 1])
        cur += max(-step, min(step, target[i] - cur))
        path.append((ts[i], cur))
    kf = [(t0, path[0][1])]
    for t, x in path:
        if t - kf[-1][0] >= KEY_EVERY:
            kf.append((t, x))
    if t1 - kf[-1][0] > 1e-3:
        kf.append((t1, path[-1][1]))
    return kf, True


def _lin(kf):
    if len(kf) == 1:
        return f"{kf[0][1]:.1f}"
    (t0, x0), (t1, x1) = kf[0], kf[1]
    seg = f"{x0:.1f}+({x1 - x0:.2f})*(t-{t0:.3f})/{t1 - t0:.3f}"
    return seg if len(kf) == 2 else f"if(lt(t,{t1:.3f}),{seg},{_lin(kf[1:])})"


def x_expr(plans):
    """ffmpeg expression in t for the crop's left edge. plans: [(shot_start, shot_end, keyframes)]."""
    e = _lin(plans[-1][2])
    for _, t1, kf in reversed(plans[:-1]):
        e = f"if(lt(t,{t1:.3f}),{_lin(kf)},{e})"
    return e


def x_at(plans, t):
    """Python twin of x_expr, used by the tests."""
    plan = next((p for p in plans if t < p[1]), plans[-1])
    kf = plan[2]
    for (ta, xa), (tb, xb) in zip(kf, kf[1:]):
        if t < tb:
            return xa + (xb - xa) * (t - ta) / (tb - ta)
    return kf[-1][1]


def caption_filter(text, out, w, h):
    """Write <out>.ass and return the ffmpeg filter that draws `text` on a w x h video: black on a white box,
    centred, 15% down (below TikTok's top tabs). libass wraps long lines."""
    path = os.path.splitext(out)[0] + ".ass"
    text = re.sub("[\U00010000-\U0010FFFF\u2600-\u27BF\uFE0F\u200D]", "", text)  # emoji would draw as flat outlines
    text = " ".join(re.sub(r"[{}\\]", "", text).split())  # { } and backslash are ASS control characters
    rw = round(1920 * w / h)  # layout canvas with the video's shape, so letters are not stretched
    size = round(min(rw, 1920) * 0.055)
    side = round(rw * 0.09)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"""[Script Info]
ScriptType: v4.00+
PlayResX: {rw}
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Arial,{size},&H00000000,&H00FFFFFF,&H00FFFFFF,-1,3,14,0,8,{side},{side},288,1

[Events]
Format: Layer, Start, End, Style, Text
Dialogue: 0,0:00:00.00,9:00:00.00,Cap,{text}
""")
    return "ass=filename='" + path.replace("\\", "/").replace(":", "\\:") + "'"


def crop_clip(src, out, mode="subject", start=None, end=None, faces=face_samples, caption=None):
    """Write `out` as a 9:16 crop of src (or of src[start:end]). Returns {"mode", "shots", "face_shots"}."""
    w, h, full = probe(src)
    dur = (end - start) if start is not None else full
    seek = ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}"] if start is not None else []
    cw, ch = crop_size(w, h)
    info = {"mode": mode, "shots": 0, "face_shots": 0}
    if mode == "subject":
        shots = find_shots(src, dur, seek)
        samples = faces(src, w, h, dur, seek)
        plans = []
        for t0, t1 in shots:
            kf, used = plan_shot([s for s in samples if t0 <= s[0] < t1], t0, t1, w, cw)
            plans.append((t0, t1, kf))
            info["face_shots"] += used
        info["shots"] = len(shots)
        expr = x_expr(plans)
    else:
        expr = f"{(w - cw) / 2:.1f}"
    vf = f"crop=w={cw}:h={ch}:x='{expr}':y='(in_h-out_h)/2'"
    if caption:
        vf += "," + caption_filter(caption, out, cw, ch)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *seek, "-i", src, "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", out], check=True)
    return info


def describe(info):
    if info["mode"] != "subject":
        return "centre crop (--crop center)"
    n, k = info["shots"], info["face_shots"]
    if k == 0:
        return f"{n} shot(s), no face found: centre crop"
    return f"{n} shot(s), followed a face in {k}" + (f", centre in {n - k}" if n > k else "")
