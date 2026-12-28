"""Two-pass yt-dlp download: small audio-only file first (for transcription), then only the chosen time ranges.
Range downloads retry on network errors and keep finished clips, so a re-run only fetches what is missing."""
import glob
import hashlib
import os
import re
import time

import yt_dlp
from yt_dlp.utils import DownloadError, download_range_func

AUDIO_FORMAT = "ba[abr<=64]/ba[abr<=128]/ba/b"  # smallest decent audio; plenty for speech recognition
RETRY_WAITS = (5, 15, 30)  # seconds between the 4 attempts per clip

# Applies to every yt-dlp request (page/metadata, the native audio download).
NET_OPTS = {"retries": 10, "fragment_retries": 10, "extractor_retries": 5, "file_access_retries": 5,
            "socket_timeout": 30}

# yt-dlp always hands a time-range download to its ffmpeg downloader (yt_dlp/downloader/__init__.py:
# anything with section_start/section_end becomes FFmpegFD), and the native HTTP downloader cannot cut a
# range. So the retry/reconnect settings go to ffmpeg's input instead.
FFMPEG_INPUT_ARGS = ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_on_network_error", "1",
                     "-reconnect_delay_max", "10", "-rw_timeout", "30000000"]


def video_format(max_height):
    h = f"[height<={max_height}]"
    # the last choices are for sites that do not report a height: unknown is allowed, else the smallest there is
    u = f"[height<=?{max_height}]"
    return f"bv*{h}[ext=mp4]+ba[ext=m4a]/b{h}[ext=mp4]/bv*{h}+ba/b{h}/bv*{u}+ba/b{u}/wv*+ba/w"

# (substring of yt-dlp message, human explanation) - first match wins. These are permanent: never retried.
_REASONS = [
    ("private video", "The video is private. Only its owner can access it."),
    ("sign in to confirm your age", "The video is age-restricted. Log in in your browser and set download.cookies_from_browser (e.g. \"chrome\") in config.json, or pick another video."),
    ("age-restricted", "The video is age-restricted. Log in in your browser and set download.cookies_from_browser (e.g. \"chrome\") in config.json, or pick another video."),
    ("not available in your country", "The video is geo-blocked in your region."),
    ("blocked it in your country", "The video is geo-blocked in your region."),
    ("members-only", "The video is members-only."),
    ("has been removed", "The video was removed."),
    ("video unavailable", "The video is unavailable (deleted, removed, or never existed)."),
    ("is not available", "The video is unavailable."),
    ("drm protected", "This site protects its videos (DRM), so they cannot be downloaded."),
    ("login required", "This site needs a login. Set download.cookies_from_browser (e.g. \"chrome\") in config.json."),
    ("use --cookies", "This site only gives the video to logged-in users. Log in to it in your browser and set download.cookies_from_browser (e.g. \"chrome\") in config.json."),
    ("unsupported url", "This URL is not supported by yt-dlp."),
    ("sign in to confirm you", "The site wants a login/bot check. Set download.cookies_from_browser in config.json."),
]

# ffmpeg reports a Windows socket error as an unsigned exit code, e.g. 4294957242 == -10054
_WSA = {-10054: "connection reset by the server (WSAECONNRESET)", -10053: "connection aborted (WSAECONNABORTED)",
        -10060: "connection timed out (WSAETIMEDOUT)", -10061: "connection refused (WSAECONNREFUSED)",
        -10051: "network unreachable", -10065: "host unreachable", -138: "network connection failed"}


class DownloadFailed(Exception):
    def __init__(self, msg, retryable=False):
        super().__init__(msg)
        self.retryable = retryable


def explain(msg):
    low = msg.lower()
    for key, text in _REASONS:
        if key in low:
            return text
    if m := re.search(r"ffmpeg exited with code (\d+)", low):
        code = int(m.group(1))
        code = code - 2 ** 32 if code >= 2 ** 31 else code
        return f"ffmpeg stopped with code {code}: " + _WSA.get(code, "most likely a dropped network connection")
    return f"Download failed: {msg}"


def _retryable(msg):
    low = msg.lower()
    return not any(key in low for key, _ in _REASONS)


def _run(url, opts, download, cookies):
    opts = {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True, **NET_OPTS, **opts}
    if cookies:
        opts["cookiesfrombrowser"] = (cookies,)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            return ydl.extract_info(url, download=download)
    except DownloadError as e:
        raise DownloadFailed(explain(str(e)), _retryable(str(e))) from e
    except OSError as e:  # socket errors that escape yt-dlp's own handling
        raise DownloadFailed(f"Network or file error: {e}", True) from e


def video_info(url, cookies=None):
    """Metadata only, no media is downloaded. Also surfaces private/geo-blocked errors early."""
    info = _run(url, {"extract_flat": "in_playlist"}, False, cookies)
    if info.get("_type") == "playlist":
        raise DownloadFailed("That link holds several videos. Send the link to one video.")
    if info.get("is_live"):
        raise DownloadFailed("That stream is still live. Send the link again after it ends.")
    return info


def video_key(info, url):
    """Name for a video's cached files. YouTube/Twitch ids are unique; other sites reuse ids like "video",
    so those get a hash of the page address (otherwise one video would reuse another's transcript)."""
    if info.get("extractor_key") in ("Youtube", "TwitchVod", "TwitchClips"):
        return info["id"]
    page = info.get("webpage_url") or url
    return re.sub(r"[^\w-]", "_", str(info["id"]))[:40] + "_" + hashlib.sha1(page.encode()).hexdigest()[:8]


def _mb(paths):
    return sum(os.path.getsize(p) for p in paths) / 1e6


def download_audio(url, stem, out_dir, cookies=None):
    """Pass 1. Reuses an audio file already in out_dir."""
    have = [p for p in glob.glob(f"{glob.escape(out_dir)}/{stem}.audio.*") if not p.endswith((".part", ".ytdl"))]
    if have:
        print(f"pass 1 (audio): reusing {have[0]}")
        return have[0]
    info = _run(url, {"format": AUDIO_FORMAT, "outtmpl": f"{out_dir}/{stem}.audio.%(ext)s"}, True, cookies)
    path = info["requested_downloads"][0]["filepath"]
    print(f"pass 1 (audio): {_mb([path]):.1f} MB")
    return path


def range_path(out_dir, stem, start, end, max_height):
    """Where a finished clip piece lives. The name is the time range, so a re-run finds it again."""
    return f"{out_dir}/{stem}.h{max_height}.{round(start * 1000)}-{round(end * 1000)}.mp4"


def download_ranges(url, ranges, stem, out_dir, max_height=1080, cookies=None, sleep=time.sleep, on_piece=None):
    """Pass 2. One yt-dlp call per (start, end) range, each retried on failure (RETRY_WAITS between attempts).
    Returns [(path, None) | (None, reason)] in order. A clip that still fails is reported and skipped; finished
    pieces stay on disk and are not downloaded again on a re-run (the caller deletes them when everything worked).
    shortcut: each call re-reads the page metadata (a few KB, no media); fine for <=10-20 clips."""
    results, total = [], len(ranges)
    tmp = f"{out_dir}/{stem}.dl"

    def add(r):  # on_piece(index, (path, reason)) fires as each range finishes, so callers can use clips while the rest download
        results.append(r)
        if on_piece:
            on_piece(len(results) - 1, r)
    for n, (start, end) in enumerate(ranges, 1):
        final = range_path(out_dir, stem, start, end, max_height)
        tag = f"clip {n}/{total} ({start:.0f}-{end:.0f}s)"
        if os.path.exists(final) and os.path.getsize(final) > 0:
            print(f"{tag}: already downloaded, skipping")
            add((final, None))
            continue
        opts = {
            "format": video_format(max_height),
            "merge_output_format": "mp4",
            "outtmpl": f"{tmp}.%(ext)s",
            "download_ranges": download_range_func(None, [(start, end)]),
            "force_keyframes_at_cuts": True,
            "external_downloader_args": {"ffmpeg_i": FFMPEG_INPUT_ARGS},
        }
        err = None
        for attempt in range(len(RETRY_WAITS) + 1):
            for p in glob.glob(f"{glob.escape(tmp)}.*"):  # leftovers of a failed attempt
                os.remove(p)
            try:
                path = _run(url, opts, True, cookies)["requested_downloads"][0]["filepath"]
                os.replace(path, final)  # the final name only ever holds a complete file
                err = None
                break
            except DownloadFailed as e:
                err = e
                if not e.retryable or attempt == len(RETRY_WAITS):
                    break
                print(f"{tag}: attempt {attempt + 1} failed ({e}); retrying in {RETRY_WAITS[attempt]}s")
                sleep(RETRY_WAITS[attempt])
        for p in glob.glob(f"{glob.escape(tmp)}.*"):
            os.remove(p)
        if err is None:
            print(f"{tag}: downloaded ({_mb([final]):.1f} MB)")
            add((final, None))
        else:
            print(f"{tag}: FAILED, skipping: {err}")
            add((None, str(err)))
    got = [p for p, _ in results if p]
    print(f"pass 2 (video ranges, <= {max_height}p): {len(got)} of {total} clips, {_mb(got):.1f} MB on disk")
    return results
