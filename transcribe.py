"""Word-level transcription: Groq hosted Whisper (chunked, resumable) or local faster-whisper. Cached as JSON."""
import json
import math
import os
import shutil
import subprocess
import time

from openai import OpenAI, OpenAIError, RateLimitError

# Groq's free tier accepts uploads up to 25 MB; stay under that with a margin.
MAX_UPLOAD_MB = 24
MAX_WAIT = 120  # seconds; a longer Retry-After (e.g. hourly audio quota) stops the run so you can resume later


class TranscribeError(RuntimeError):
    pass


def _extract(src, out, start=None, dur=None):
    # 16 kHz mono mp3 @ 32 kbps: ~0.24 MB per minute, so a 10 min chunk is ~2.4 MB
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.2f}", "-t", f"{dur:.2f}"]
    subprocess.run(cmd + ["-i", src, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", out], check=True)


def _duration(src):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", src],
                       capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def _local(src, size):
    from faster_whisper import WhisperModel
    model = WhisperModel(size, device="auto", compute_type="int8")
    segs, info = model.transcribe(src, word_timestamps=True, vad_filter=True)
    words = [{"word": w.word.strip(), "start": w.start, "end": w.end} for s in segs for w in s.words]
    return words, info.language


def _plan(duration, step, overlap):
    """(start, end) per chunk: each starts every `step` s and runs `overlap` s into the next one."""
    n = max(1, math.ceil((duration - overlap) / step))
    return [(i * step, min(duration, i * step + step + overlap)) for i in range(n)]


def _merge(chunks, step, overlap):
    """chunks: per-chunk word lists with absolute times. Each overlap is split at its midpoint, so every
    word is kept exactly once and words near a chunk edge (least reliable) are dropped in favour of the
    neighbour's interior copy."""
    words, n = [], len(chunks)
    for i, ws in enumerate(chunks):
        lo = 0 if i == 0 else i * step + overlap / 2
        hi = float("inf") if i == n - 1 else (i + 1) * step + overlap / 2
        words += [w for w in ws if lo <= w["start"] < hi]
    return words


def _with_retry(fn, attempts=5, sleep=time.sleep):
    for a in range(attempts):
        try:
            return fn()
        except RateLimitError as e:
            ra = e.response.headers.get("retry-after", "")
            wait = float(ra) if ra.replace(".", "", 1).isdigit() else 5 * 2 ** a
            if a == attempts - 1 or wait > MAX_WAIT:
                raise TranscribeError(f"Groq rate limit (429); the next retry would need {wait:.0f}s.") from e
            print(f"  rate limited (429), waiting {wait:.0f}s...")
            sleep(wait)
        except OpenAIError as e:
            raise TranscribeError(f"Groq error: {e}") from e


def _groq_chunked(src, cfg, work_dir, stem):
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise TranscribeError("transcribe.backend is 'groq' but GROQ_API_KEY is not set")
    model = cfg.get("groq_model", "whisper-large-v3-turbo")
    step, overlap = cfg.get("chunk_sec", 600), cfg.get("overlap_sec", 6)
    client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key, max_retries=0, timeout=300)

    plan = _plan(_duration(src), step, overlap)
    n = len(plan)
    cdir = os.path.join(work_dir, f"{stem}.chunks-{step}-{overlap}-{model.replace('/', '_')}")
    os.makedirs(cdir, exist_ok=True)
    chunks, lang = [], None
    for i, (start, end) in enumerate(plan):
        done = os.path.join(cdir, f"chunk_{i:03d}.json")
        label = f"chunk {i + 1}/{n} ({start / 60:.1f}-{end / 60:.1f} min)"
        if os.path.exists(done):
            print(f"{label}: already done")
            with open(done, encoding="utf-8") as f:
                d = json.load(f)
        else:
            print(f"{label}: transcribing")
            mp3 = os.path.join(cdir, f"chunk_{i:03d}.mp3")
            try:
                _extract(src, mp3, start, end - start)
                mb = os.path.getsize(mp3) / 1e6
                if mb > MAX_UPLOAD_MB:
                    raise TranscribeError(f"{label} is {mb:.1f} MB, over the {MAX_UPLOAD_MB} MB upload limit; "
                                          "lower transcribe.chunk_sec in config.json")

                def call():
                    with open(mp3, "rb") as f:
                        return client.audio.transcriptions.create(
                            model=model, file=f, response_format="verbose_json",
                            timestamp_granularities=["word"]).model_dump()
                try:
                    r = _with_retry(call)
                except TranscribeError as e:
                    raise TranscribeError(f"{e} Stopped at {label}; {i} of {n} chunks are saved in {cdir}. "
                                          "Re-run the same command to resume.") from e
            finally:
                if os.path.exists(mp3):
                    os.remove(mp3)
            d = {"language": r.get("language"),
                 "words": [{"word": w["word"].strip(), "start": w["start"] + start, "end": w["end"] + start}
                           for w in r.get("words") or []]}
            with open(done, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False)
        lang = lang or d["language"]
        chunks.append(d["words"])
    return _merge(chunks, step, overlap), lang, cdir


def transcribe(video, cfg, work_dir="work", stem=None):
    """Return {"language", "words":[{word,start,end}]}; reuses work/<stem>.transcript.json if present
    (then `video` may be None). `video` can be any audio or video file."""
    os.makedirs(work_dir, exist_ok=True)
    stem = stem or os.path.splitext(os.path.basename(video))[0]
    path = os.path.join(work_dir, f"{stem}.transcript.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    backend = cfg.get("backend", "groq")
    cdir = None
    if backend == "groq":
        words, lang, cdir = _groq_chunked(video, cfg, work_dir, stem)
    elif backend == "local":
        audio = os.path.join(work_dir, f"{stem}.mp3")
        _extract(video, audio)
        try:
            words, lang = _local(audio, cfg.get("model_size", "small"))
        finally:
            os.remove(audio)
    else:
        raise ValueError(f"unknown transcribe.backend: {backend!r} (use 'groq' or 'local')")
    out = {"language": lang, "words": words}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    if cdir:
        shutil.rmtree(cdir)  # transcript is the cache now; chunk files were only for resuming
    return out
