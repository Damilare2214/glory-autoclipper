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

from crop import caption_filter, crop_clip, describe, probe, require_opencv
from captions import auto_campaign, format_captions, suggest
from download import DownloadFailed, download_audio, download_ranges, range_path, video_info, video_key
from select_clips import select_clips
from transcribe import TranscribeError, transcribe

PAD = 0.3  # seconds of tail so the last word isn't clipped


def cut(src, out, start=None, end=None, caption=None):
    """Re-encode without cropping: a range of src (or all of it), with the caption drawn on if given."""
    seek = ["-ss", f"{start:.2f}", "-to", f"{end:.2f}"] if start is not None else []
    vf = ["-vf", caption_filter(caption, out, *probe(src)[:2])] if caption else []
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *seek, "-i", src, *vf,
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
    ap.add_argument("--include-used", action="store_true",
                    help="ignore the history of earlier runs and allow the same moments again (default: new moments only)")
    ap.add_argument("--clips", type=int, metavar="N", help="output up to N clips (overrides clip.top_n)")
    ap.add_argument("--min", type=float, metavar="SEC", help="shortest clip in seconds (overrides clip.min_sec)")
    ap.add_argument("--max", type=float, metavar="SEC", help="longest clip in seconds (overrides clip.max_sec)")
    ap.add_argument("--campaign", metavar="NAME", help="write TikTok caption suggestions using campaigns/NAME.json; "
                    "'auto' picks the campaign whose keywords match the video's title, else plain captions from the clip text")
    args = ap.parse_args()
    campaign, auto = None, args.campaign == "auto"
    if args.campaign and not auto:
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

    audio, label = None, ""
    try:
        if local:
            stem = os.path.splitext(os.path.basename(args.url))[0]
            label = stem
        else:
            info = video_info(args.url, cookies)  # a small metadata request, no media
            stem = video_key(info, args.url)
            label = " ".join([info.get("title") or "", info.get("channel") or "", " ".join(info.get("tags") or [])])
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

    if auto:
        campaign = auto_campaign(label, "campaigns")
        print(f"campaign (picked from the video): {campaign['name']}")

    # clips made on earlier runs of this video are skipped, so the same link again means NEW clips
    used_path = os.path.join(cfg["work_dir"], f"{stem}.used.json")
    keep_history = not (args.recrop or args.include_used)  # --recrop must pick the same clips again
    used = []
    old_run = os.path.join(cfg["clips_dir"], f"{stem}.json")  # runs from before this history existed left only this file
    src = used_path if os.path.exists(used_path) else old_run
    if keep_history and os.path.exists(src):
        with open(src, encoding="utf-8") as f:
            used = [(u["start"], u["end"]) if isinstance(u, dict) else tuple(u) for u in json.load(f)]
        with open(used_path, "w", encoding="utf-8") as f:  # saved now: the old file gets overwritten by this run
            json.dump(used, f)
    print("selecting clips..." + (f" (skipping {len(used)} already used)" if used else ""))
    try:
        picks = select_clips(words, cfg["clip"], cfg["providers"], cfg["work_dir"], stem,
                             args.best_available, used)
    except RuntimeError as e:
        sys.exit(f"error: {e}")

    raw_dir = os.path.join(cfg["work_dir"], "raw", stem)  # uncropped pieces, kept so --recrop never re-downloads
    ranges = [(c["start"], c["end"] + PAD) for c in picks]
    names = [re.sub(r"[^\w\- ]", "", c["title"]).strip().replace(" ", "_")[:50] or "clip" for c in picks]
    outs = [os.path.join(cfg["clips_dir"], f"{stem}_{n:02d}_{name}.mp4") for n, name in enumerate(names, 1)]

    texts = [None] * len(picks)  # the caption drawn onto each clip
    if campaign:  # captions first (they only need the transcript), so every clip can go out with its caption the moment it is cut
        header = f"# video: {stem} | campaign: {campaign['name']}"
        try:
            caps = suggest([{"text": c["text"]} for c in picks], campaign, cfg["providers"], cfg["clip"],
                           os.path.join(cfg["work_dir"], f"{stem}.captions.json"))
            texts = [r["captions"][0] if r["captions"] else None for r in caps]
            report = format_captions([(os.path.basename(o), r) for o, r in zip(outs, caps)], header)
        except RuntimeError as e:
            report = f"{header}\n\ncaptions failed (clips are fine; re-run to retry): {e}\n"
        print(f"\n{report}")
        with open(os.path.join(cfg["clips_dir"], "captions.txt"), "w", encoding="utf-8") as f:
            f.write(report)  # always overwritten, so it never shows another run's captions

    meta, failed = [], []
    vertical = cfg["clip"]["vertical"]

    def finish(i, piece, err):
        """Cut/crop clip i, then announce it ("ready: <file>") so the Telegram bot can send it right away."""
        c, out, note = picks[i], outs[i], ""
        try:
            if err:
                raise RuntimeError(err)
            if local and vertical:
                note = describe(crop_clip(args.url, out, mode, c["start"], c["end"] + PAD, caption=texts[i]))
            elif local:
                cut(args.url, out, c["start"], c["end"] + PAD, texts[i])
            elif vertical:
                note = describe(crop_clip(piece, out, mode, caption=texts[i]))
            elif texts[i]:
                cut(piece, out, caption=texts[i])
            else:
                shutil.copy2(piece, out)  # already cut and keyframe-accurate
        except (RuntimeError, subprocess.CalledProcessError) as e:
            failed.append(f"clip {i + 1} ({c['start']:.0f}-{c['end']:.0f}s): {e}")
            return
        meta.append({"file": out, **{k: c[k] for k in ("start", "end", "score", "title", "reason")}})
        if keep_history:  # recorded per clip, so a crash later in the batch still remembers what was already made
            used.append((c["start"], c["end"]))
            with open(used_path, "w", encoding="utf-8") as f:
                json.dump(used, f)
        below = " (below min_score)" if c["score"] < cfg["clip"]["min_score"] else ""
        print(f"[{c['score']:.0f}]{below} {out}\n     {c['reason']}" + (f"\n     crop: {note}" if note else ""))
        print(f"ready: {out}", flush=True)

    if local:
        for i in range(len(picks)):
            finish(i, None, None)
    elif args.recrop:
        for i, (a, b) in enumerate(ranges):
            p = range_path(raw_dir, stem, a, b, dl["max_height"])
            finish(i, p if os.path.exists(p) else None, None if os.path.exists(p) else f"no saved piece for this clip in {raw_dir}")
    else:
        os.makedirs(raw_dir, exist_ok=True)
        download_ranges(args.url, ranges, stem, raw_dir, dl["max_height"], cookies, on_piece=lambda i, r: finish(i, *r))
    with open(os.path.join(cfg["clips_dir"], f"{stem}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    verb = "cut" if local else "recropped" if args.recrop else "downloaded"
    print(f"\n{len(meta)} of {len(picks)} clips {verb}" + (f", {len(failed)} failed: re-run to retry" if failed else ""))
    for line in failed:
        print(f"  failed: {line}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
