"""python clipper.py "<video url or local file>" [--config config.json]

URL: pass 1 downloads audio only -> transcribe + score; pass 2 downloads just the chosen time ranges.
Local file: used directly, no download."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))  # API keys, so no per-session setup

from crop import crop_clip, describe, require_opencv
from captions import format_captions, suggest
from download import DownloadFailed, download_audio, download_ranges, range_path, video_id
from select_clips import select_clips
from transcribe import TranscribeError, transcribe

PAD = 0.3  # seconds of tail so the last word isn't clipped


def cut(src, out, start, end):
    """Plain cut of a local file (no crop)."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-to", f"{end:.2f}", "-i", src,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac",
                    "-movflags", "+faststart", out], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--best-available", action="store_true",
                    help="fill up to --clips N: clips that reach clip.min_score first, then the next-best "
                         "non-overlapping ones (marked '(below min_score)')")
    ap.add_argument("--vertical", action=argparse.BooleanOptionalAction,
                    help="crop clips to 9:16 (--no-vertical to keep the original shape); default: clip.vertical in config")
    ap.add_argument("--crop", choices=("center", "subject"),
                    help="how --vertical crops: centred, or following the main face (overrides clip.crop_mode)")
    ap.add_argument("--recrop", action="store_true",
                    help="rebuild the clips from the saved uncropped pieces in work/raw/<id>/ without downloading video")
    ap.add_argument("--clips", type=int, metavar="N", help="output up to N clips (overrides clip.top_n)")
    ap.add_argument("--min", type=float, metavar="SEC", help="shortest clip in seconds (overrides clip.min_sec)")
    ap.add_argument("--max", type=float, metavar="SEC", help="longest clip in seconds (overrides clip.max_sec)")
    ap.add_argument("--campaign", metavar="NAME", help="write TikTok caption suggestions using campaigns/NAME.json")
    args = ap.parse_args()
    campaign = None
    if args.campaign:
        path = os.path.join("campaigns", f"{args.campaign}.json")
        if not os.path.exists(path):
            ap.error(f"no campaign file {path}")
        with open(path, encoding="utf-8") as f:
            campaign = json.load(f)
    if args.clips is not None and args.clips < 1:
        ap.error("--clips must be at least 1")
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    for name, key in (("min", "min_sec"), ("max", "max_sec")):
        if getattr(args, name) is not None:
            cfg["clip"][key] = getattr(args, name)
    if not 0 < cfg["clip"]["min_sec"] < cfg["clip"]["max_sec"]:
        ap.error(f"need 0 < min < max, got min={cfg['clip']['min_sec']} max={cfg['clip']['max_sec']}")
    if args.vertical is not None:
        cfg["clip"]["vertical"] = args.vertical
    if args.clips is not None:
        cfg["clip"]["top_n"] = args.clips
    if args.crop is not None:
        cfg["clip"]["crop_mode"] = args.crop
    mode = cfg["clip"].setdefault("crop_mode", "subject")
    if mode not in ("center", "subject"):
        ap.error(f"clip.crop_mode must be 'center' or 'subject', got {mode!r}")
    if cfg["clip"]["vertical"] and mode == "subject":
        require_opencv()  # fail now, not after the downloads
    dl, dl_dir = cfg["download"], cfg["downloads_dir"]
    cookies = dl.get("cookies_from_browser")
    local = os.path.exists(args.url)
    if args.recrop and local:
        ap.error("--recrop is for downloaded videos; for a local file just run it again with the crop you want")
    os.makedirs(cfg["work_dir"], exist_ok=True)
    os.makedirs(cfg["clips_dir"], exist_ok=True)

    audio = None
    try:
        if local:
            stem = os.path.splitext(os.path.basename(args.url))[0]
        else:
            stem = video_id(args.url, cookies)  # a small metadata request, no media
            if not os.path.exists(os.path.join(cfg["work_dir"], f"{stem}.transcript.json")):
                if args.recrop:
                    sys.exit("error: nothing to recrop yet: run once without --recrop first")
                audio = download_audio(args.url, stem, dl_dir, cookies)
    except DownloadFailed as e:
        sys.exit(f"error: {e}")

    print("transcribing...")
    try:
        words = transcribe(args.url if local else audio, cfg["transcribe"], cfg["work_dir"], stem)["words"]
    except TranscribeError as e:
        sys.exit(f"error: {e}")
    if audio:
        os.remove(audio)  # transcript is cached; audio no longer needed

    print("selecting clips...")
    try:
        picks = select_clips(words, cfg["clip"], cfg["providers"], cfg["work_dir"], stem,
                             args.best_available)
    except RuntimeError as e:
        sys.exit(f"error: {e}")

    raw_dir = os.path.join(cfg["work_dir"], "raw", stem)  # uncropped pieces, kept so --recrop never re-downloads
    ranges = [(c["start"], c["end"] + PAD) for c in picks]
    if local:
        results = [(None, None)] * len(picks)
    elif args.recrop:
        have = [range_path(raw_dir, stem, a, b, dl["max_height"]) for a, b in ranges]
        results = [(p, None) if os.path.exists(p) else (None, f"no saved piece for this clip in {raw_dir}") for p in have]
    else:
        os.makedirs(raw_dir, exist_ok=True)
        results = download_ranges(args.url, ranges, stem, raw_dir, dl["max_height"], cookies)
    meta, failed, texts = [], [], []
    vertical = cfg["clip"]["vertical"]
    for n, (c, (piece, err)) in enumerate(zip(picks, results), 1):
        name = re.sub(r"[^\w\- ]", "", c["title"]).strip().replace(" ", "_")[:50] or "clip"
        out = os.path.join(cfg["clips_dir"], f"{stem}_{n:02d}_{name}.mp4")
        note = ""
        try:
            if err:
                raise RuntimeError(err)
            if local and vertical:
                note = describe(crop_clip(args.url, out, mode, c["start"], c["end"] + PAD))
            elif local:
                cut(args.url, out, c["start"], c["end"] + PAD)
            elif vertical:
                note = describe(crop_clip(piece, out, mode))
            else:
                shutil.copy2(piece, out)  # already cut and keyframe-accurate
        except (RuntimeError, subprocess.CalledProcessError) as e:
            failed.append(f"clip {n} ({c['start']:.0f}-{c['end']:.0f}s): {e}")
            continue
        meta.append({"file": out, **{k: c[k] for k in ("start", "end", "score", "title", "reason")}})
        texts.append(c["text"])
        below = " (below min_score)" if c["score"] < cfg["clip"]["min_score"] else ""
        print(f"[{c['score']:.0f}]{below} {out}\n     {c['reason']}" + (f"\n     crop: {note}" if note else ""))
    with open(os.path.join(cfg["clips_dir"], f"{stem}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    if campaign and meta:
        header = f"# video: {stem} | campaign: {campaign['name']}"
        try:
            caps = suggest([{"text": t} for t in texts], campaign, cfg["providers"], cfg["clip"],
                           os.path.join(cfg["work_dir"], f"{stem}.captions.json"))
            report = format_captions([(os.path.basename(m["file"]), r) for m, r in zip(meta, caps)], header)
        except RuntimeError as e:
            report = f"{header}\n\ncaptions failed (clips are fine; re-run to retry): {e}\n"
            print(f"\n{report}")
        else:
            print(f"\n{report}")
        with open(os.path.join(cfg["clips_dir"], "captions.txt"), "w", encoding="utf-8") as f:
            f.write(report)  # always overwritten, so it never shows another run's captions

    verb = "cut" if local else "recropped" if args.recrop else "downloaded"
    print(f"\n{len(meta)} of {len(picks)} clips {verb}" + (f", {len(failed)} failed: re-run to retry" if failed else ""))
    for line in failed:
        print(f"  failed: {line}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
