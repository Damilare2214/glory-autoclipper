"""Offline checks (no network): python test_select.py"""
import select_clips as s
from download import explain


def fake_words(n_sentences=40, per=8, dur=0.5):
    words, t = [], 0.0
    for i in range(n_sentences):
        for k in range(per):
            w = f"w{i}_{k}" + ("." if k == per - 1 else "")
            words.append({"word": w, "start": t, "end": t + dur})
            t += dur
    return words


words = fake_words()
sents = s.build_sentences(words)
assert len(sents) == 40 and sents[0]["end"] == 4.0

cands = s.build_candidates(sents, 15, 60, 150)
assert cands
for c in cands:
    assert 15 <= c["end"] - c["start"] <= 60
    assert c["text"].split()[0].startswith("w") and c["text"].split()[0].endswith("_0")  # starts on sentence start
    assert c["text"].endswith(".")                                                      # ends on sentence end
    assert c["hook"]
assert len(s.build_candidates(sents, 15, 60, 5)) == 5
assert abs(cands[0]["end"] - cands[0]["start"] - 37.5) <= 2  # one window per moment, near the middle of 15-60

ids = {0, 1}
ok = '```json\n{"results":[{"id":0,"score":80,"reason":"r","title":"t"},{"id":1,"score":120,"reason":"r","title":"t"}]}\n```'
assert s._parse(ok, ids)[1]["score"] == 100
try:
    s._parse('{"results":[{"id":0,"score":1,"reason":"r","title":"t"}]}', ids)
    raise SystemExit("missing id should fail")
except ValueError:
    pass

noisy = 'Let me think {about it}. Here you go:\n{"results":[{"id":0,"score":70,"reason":"r","title":"t"},{"id":1,"score":5,"reason":"r","title":"t"}]}\nHope that helps [1].'
assert s._parse(noisy, ids)[0]["score"] == 70
assert s._parse('[{"id":0,"score":1,"reason":"r","title":"t"},{"id":1,"score":2,"reason":"r","title":"t"}]', ids)[1]["score"] == 2
for bad in (None, "", "no json here"):
    try:
        s._parse(bad, ids)
        raise SystemExit("empty/garbage reply should fail")
    except ValueError:
        pass

from types import SimpleNamespace

import openai
import transcribe as t

# chunk plan: 25 min video, 10 min step, 6 s overlap
plan = t._plan(1500, 600, 6)
assert plan == [(0, 606), (600, 1206), (1200, 1500)], plan
assert t._plan(600, 600, 6) == [(0, 600)] and t._plan(5, 600, 6) == [(0, 5)]
assert t._plan(1203, 600, 6) == [(0, 606), (600, 1203)]

# merge: a 1 word/s stream, each chunk sees its own window (so overlap words appear twice); no dup, no gap
truth = [{"word": f"w{i}", "start": float(i), "end": i + 0.5} for i in range(1500)]
chunks = [[w for w in truth if a <= w["start"] < b] for a, b in plan]
assert sum(map(len, chunks)) > len(truth)  # overlap really duplicated words
assert t._merge(chunks, 600, 6) == truth


def rate_limited(retry_after):
    e = openai.RateLimitError.__new__(openai.RateLimitError)  # skips the SDK's HTTP-client-specific constructor
    e.response = SimpleNamespace(headers={"retry-after": retry_after})
    return e


calls, waits = [], []
def flaky():
    calls.append(1)
    if len(calls) < 3:
        raise rate_limited("2")
    return "done"
assert t._with_retry(flaky, sleep=waits.append) == "done" and waits == [2.0, 2.0]
for ra in ("1", "9999"):  # exhausted attempts, then Retry-After beyond MAX_WAIT: both stop with a clear error
    try:
        t._with_retry(lambda: (_ for _ in ()).throw(rate_limited(ra)), sleep=lambda s: None)
        raise SystemExit("should have stopped")
    except t.TranscribeError as e:
        assert "429" in str(e)

# ---- rate-limit handling ----
GROQ_MSG = ("Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM): "
            "Limit 8000, Used 6000, Requested 3000. Please try again in 7m12.5s.")
assert s._secs("7m12.5s") == 432.5 and s._secs("850ms") == 0.85 and s._secs("2h1m") == 7260


def rl(msg, retry_after=None):
    e = rate_limited(retry_after or "")
    e.args = (msg,)
    if not retry_after:
        e.response.headers = {}
    return e


msg, wait, too_big, ra = s._rate_info(rl(GROQ_MSG, "5"))
assert (wait, too_big, ra) == (5.0, False, "5")
assert s._rate_info(rl(GROQ_MSG))[1] == 432.5
assert s._rate_info(rl(GROQ_MSG.replace("Used 6000, Requested 3000", "Used 0, Requested 9000")))[2] is True


class FakeClient:  # stands in for OpenAI(...); errors are consumed one per call
    def __init__(self, errors):
        self.errors, self.calls = errors, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="ok"))])


P = {"name": "p", "base_url": "x", "api_key_env": "PATH", "model": "m"}
slept, real_sleep, real_openai = [], s.time.sleep, s.OpenAI
s.time.sleep = slept.append
try:
    fake = FakeClient([rl(GROQ_MSG, "5")])
    s.OpenAI = lambda **kw: fake
    assert s._call(P, "u", {}) == "ok" and fake.calls == 2 and slept == [6.0]  # waited Retry-After(+1s) on the SAME provider
    for errs in ([rl(GROQ_MSG)], [rl(GROQ_MSG.replace("Used 6000, Requested 3000", "Used 0, Requested 9000"))]):
        fake = FakeClient(errs)  # 432s wait > max_wait_sec; and a request bigger than the limit
        try:
            s._call(P, "u", {})
            raise SystemExit("should be unusable")
        except s._Unusable:
            assert fake.calls == 1
finally:
    s.time.sleep, s.OpenAI = real_sleep, real_openai

# ---- incomplete scoring is reported as such, and progress is saved per batch ----
import json as _json, os as _os, tempfile
cs = s.build_candidates(s.build_sentences(fake_words(60)), 15, 60, 20)
cfg = {"batch_size": 5, "pause_sec": 0, "request_token_budget": 10**9}  # budget off: batch_size alone decides
calls = []
def fake_batch(batch, providers, dead, cfg):
    calls.append(1)
    if len(calls) == 3:
        raise RuntimeError("all providers failed:\n  p: rate limited")
    return {c["id"]: {"score": 50.0, "reason": "r", "title": "t"} for c in batch}, "p"
real_batch, s._score_batch = s._score_batch, fake_batch
try:
    with tempfile.TemporaryDirectory() as d:
        path = _os.path.join(d, "scores.json")
        try:
            s.score_candidates(cs, [], cfg, path)
            raise SystemExit("should be incomplete")
        except s.ScoringIncomplete as e:
            assert "scoring incomplete: 10 of 20" in str(e) and "re-run" in str(e), str(e)
        assert len(_json.load(open(path))) == 10  # first two batches survived
        calls.clear()
        calls.extend([0] * 10)  # resume with no failure: only the 2 remaining batches are requested
        assert len(s.score_candidates(cs, [], cfg, path)) == 20 and len(calls) == 12
finally:
    s._score_batch = real_batch

# ---- everything scored but all below min_score: say that, not "rate limited" ----
real_score, s.score_candidates = s.score_candidates, lambda c, p, cfg, path: {x["key"]: {"score": 50.0, "reason": "r", "title": "t"} for x in c}
try:
    s.select_clips(fake_words(60), {"min_sec": 15, "max_sec": 60, "max_candidates": 20, "batch_size": 5, "min_score": 60, "top_n": 3}, [], ".", "x")
    raise SystemExit("should fail")
except RuntimeError as e:
    assert "scoring complete" in str(e) and "below clip.min_score 60" in str(e), str(e)
finally:
    s.score_candidates = real_score

# ---- pauses split units and are flagged ----
def W(word, start, end):
    return {"word": word, "start": start, "end": end}


pw = [W("a", 0, .5), W("b", .6, 1), W("c", 1.1, 1.5), W("d", 2.7, 3), W("e", 3.1, 3.5)]  # 1.2 s pause before "d"
u = s.build_sentences(pw, 1.0)
assert [len(x["words"]) for x in u] == [3, 2] and [x["pause_before"] for x in u] == [True, True]
assert [len(x["words"]) for x in s.build_sentences(pw, 1.5)] == [5]  # same words, pause below the threshold: one unit
u = s.build_sentences(fake_words(2), 1.0)  # sentence ends with no pause between them
assert len(u) == 2 and u[1]["pause_before"] is False

# ---- _even: spread in time, quiet stretches are not crowded out by busy ones ----
def item(start):
    return {"start": float(start)}


busy = [item(i * 0.34) for i in range(290)]            # 290 items crammed into the first 100 s
sparse = [item(150 + i * 50) for i in range(9)]        # 9 more spread over the next 400 s
kept = s._even(busy + sparse, 20)
assert all(c in kept for c in sparse), "quiet stretches must not be dropped"
assert sum(c["start"] < 100 for c in kept) <= 5 and len(kept) <= 20


# ---- one candidate per moment: every pause is a start, window ends nearest the middle of the range ----
def paused_words(n_units=300, every=15):  # 1 s units, a 1.5 s pause before every 15th one
    ws, t = [], 0.0
    for i in range(n_units):
        if i and i % every == 0:
            t += 1.5
        for k in range(2):
            ws.append(W(f"w{i}_{k}" + ("." if k == 1 else ""), t, t + 0.5))
            t += 0.5
    return ws


pu = s.build_sentences(paused_words())
assert sum(x["pause_before"] for x in pu) == 20
allc = s.build_candidates(pu, 10, 30, 1000)
assert sum(c["pause_start"] for c in allc) == 20, "every pause point is a start"
speech_end = pu[-1]["end"]
assert all(10 <= c["end"] - c["start"] <= 30 for c in allc)
assert all(abs(c["end"] - c["start"] - 20) <= 1.5 or c["end"] == speech_end for c in allc)  # near the middle, unless cut off by the video's end
st = [c["start"] for c in allc]
assert st == sorted(st) and all(b - a >= 5 for a, b in zip(st, st[1:])), "starts are spaced, no near-duplicates"
assert len({c["start"] for c in allc}) == len(allc) and len({c["key"] for c in allc}) == len(allc)
few = s.build_candidates(pu, 10, 30, 12)  # fewer slots than pauses: only pause starts, spread over the whole video
assert 0 < len(few) <= 12 and all(c["pause_start"] for c in few)
assert min(c["start"] for c in few) < 20 and max(c["start"] for c in few) > 250

# ---- scoring batches: bounded by batch_size and by the per-request token budget ----
bc = s.build_candidates(s.build_sentences(fake_words(80)), 15, 30, 60)
bcfg2 = {"batch_size": 15, "request_token_budget": 3000}
bb = s._plan_batches(bc, bcfg2)
assert [c["id"] for b in bb for c in b] == [c["id"] for c in bc], "every candidate once, in order"
assert all(len(b) <= 15 for b in bb) and all(s._est_tokens(b, bcfg2) <= 3000 for b in bb if len(b) > 1)
assert len(s._plan_batches(bc, {"batch_size": 3, "request_token_budget": 10**9})) == -(-len(bc) // 3)
big = dict(bc[0], text="word " * 5000)
assert [len(b) for b in s._plan_batches([bc[1], big, bc[2]], bcfg2)] == [1, 1, 1]  # an oversized one goes alone

# max_tokens requested per call follows the batch size (providers count it against tokens-per-minute)
seen = []


class Spy:
    def __init__(self, **kw):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        seen.append(kw["max_tokens"])
        body = '{"results":[' + ",".join(f'{{"id":{c["id"]},"score":50,"reason":"r","title":"t"}}' for c in bc[:3]) + "]}"
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=body))])


s.OpenAI = Spy
try:
    res, used = s._score_batch(bc[:3], [P], set(), {})
    assert used == "p" and seen == [55 * 3 + 300], seen
    s._score_batch(bc[:3], [dict(P, max_tokens=100)], set(), {})
    assert seen[-1] == 100  # the provider's own cap still wins when lower
finally:
    s.OpenAI = real_openai

# ---- overlap rule: at most max_overlap seconds shared ----
A, B, C, D = (dict(start=a, end=b, score=sc_) for a, b, sc_ in ((0, 40, 80), (38, 78, 70), (30, 70, 60), (80, 120, 50)))
assert s._pick([A, B, C, D], 40, 5, 3) == [A, B, D]   # B shares 2 s with A (ok); C shares 10 s (rejected)
assert s._pick([A, B, C, D], 40, 5, 0) == [A, D]
# fill: clips that passed come first, then the next best that don't overlap them or each other
R = [dict(start=a, end=b, score=sc_) for a, b, sc_ in ((0, 20, 80), (30, 50, 70), (60, 80, 55), (5, 25, 45), (100, 120, 40), (110, 130, 30))]
first = s._pick(R, 60, 4, 3)
assert first == [R[0], R[1]]
filled = s._pick(R, 0, 4, 3, first)
assert filled == [R[0], R[1], R[2], R[4]]  # R[3] overlaps R[0] (same moment); R[5] overlaps R[4]; top_n=4 stops there

# ---- --best-available ----
real_score, s.score_candidates = s.score_candidates, lambda c, p, cfg, path: {x["key"]: {"score": 50.0, "reason": "r", "title": "t"} for x in c}
bcfg = {"min_sec": 20, "max_sec": 60, "max_candidates": 20, "batch_size": 5, "min_score": 60, "top_n": 3}
try:
    try:
        s.select_clips(fake_words(60), bcfg, [], ".", "x")
        raise SystemExit("should fail without --best-available")
    except RuntimeError as e:
        assert "--best-available" in str(e)
    got = s.select_clips(fake_words(60), bcfg, [], ".", "x", best_available=True)
    assert len(got) == 3 and all(c["score"] == 50 for c in got)
    # one clip passes min_score, --best-available fills the rest: passed clip first, the others below min_score
    s.score_candidates = lambda c, p, cfg, path: {x["key"]: {"score": 75.0 if x["id"] == 5 else 50.0, "reason": "r", "title": "t"} for x in c}
    mixed = s.select_clips(fake_words(60), bcfg, [], ".", "x", best_available=True)
    assert len(mixed) == 3 and mixed[0]["score"] == 75 and [c["score"] for c in mixed[1:]] == [50, 50]
    assert len(s.select_clips(fake_words(60), bcfg, [], ".", "x")) == 1  # without the flag: only what passed
    for i, a in enumerate(got):
        for b in got[i + 1:]:
            assert min(a["end"], b["end"]) - max(a["start"], b["start"]) <= 3
finally:
    s.score_candidates = real_score

assert "auto-generated" in s.SYSTEM.lower() and "one line of context" in s.SYSTEM.lower() and s.PROMPT_VERSION == "v4"
assert "length is not a quality factor" in s.SYSTEM.lower() and "shortest window" in s.SYSTEM.lower()

import os
import yt_dlp
import download
for fmt in (download.AUDIO_FORMAT, download.video_format(720)):  # selector syntax parses
    yt_dlp.YoutubeDL({"quiet": True}).build_format_selector(fmt)
assert "height<=720" in download.video_format(720)

assert "private" in explain("ERROR: [youtube] x: Private video. Sign in").lower()

# ---- network resilience for the clip downloads ----
assert "WSAECONNRESET" in explain("ffmpeg exited with code 4294957242")   # -10054, the error you hit
assert download._retryable("ffmpeg exited with code 4294957242") and not download._retryable("Private video")

opts_seen = []


class FakeYDL:  # records the options yt-dlp would get
    def __init__(self, opts):
        opts_seen.append(opts)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download=True):
        return {"id": "x"}


real_ydl, download.yt_dlp.YoutubeDL = download.yt_dlp.YoutubeDL, FakeYDL
try:
    download._run("u", {}, False, None)
finally:
    download.yt_dlp.YoutubeDL = real_ydl
for k in ("retries", "fragment_retries", "socket_timeout"):
    assert opts_seen[-1][k] > 0, k

real_run = download._run
with tempfile.TemporaryDirectory() as td:
    td = td.replace("\\", "/")
    state = {"calls": [], "fail": {}}   # fail: {range_start_seconds: [errors to raise, in order]}

    def fake_run(url, opts, dl, cookies):
        sec = opts["download_ranges"]  # stubbed below to just carry the range's start second
        state["calls"].append(sec)
        assert "-reconnect" in opts["external_downloader_args"]["ffmpeg_i"] and opts["force_keyframes_at_cuts"]
        if state["fail"].get(sec):
            raise state["fail"][sec].pop(0)
        path = f"{td}/x.dl.mp4"
        open(path, "wb").write(b"video")
        return {"requested_downloads": [{"filepath": path}]}

    download._run = fake_run
    real_range_func, download.download_range_func = download.download_range_func, lambda chapters, ranges: ranges[0][0]
    waits, rng = [], [(0, 10), (20, 30), (40, 50), (60, 70)]
    net = lambda: download.DownloadFailed(explain("ffmpeg exited with code 4294957242"), True)
    state["fail"] = {20: [net(), net(), net()],                      # recovers on the 4th attempt
                     40: [net(), net(), net(), net()],               # never recovers
                     60: [download.DownloadFailed("The video is private.", False)]}  # permanent: no retry
    res = download.download_ranges("u", rng, "x", td, 720, sleep=waits.append)
    assert [r[0] is not None for r in res] == [True, True, False, False]
    assert waits == [5, 15, 30] + [5, 15, 30], waits               # growing waits; permanent error added none
    assert state["calls"].count(20) == 4 and state["calls"].count(40) == 4 and state["calls"].count(60) == 1
    assert "WSAECONNRESET" in res[2][1] and "private" in res[3][1]
    assert os.path.exists(res[0][0]) and os.path.exists(res[1][0])  # successful clips are kept
    assert not [p for p in os.listdir(td) if ".dl." in p], "no temp leftovers"

    # re-run: finished clips are NOT downloaded again, only the two missing ones are tried
    state["calls"].clear()
    state["fail"] = {}
    res2 = download.download_ranges("u", rng, "x", td, 720, sleep=waits.append)
    assert state["calls"] == [40, 60] and all(r[0] for r in res2)
    # on_piece fires once per range, in order, as each finishes (this is what lets the bot send clips live)
    seen = []
    download.download_ranges("u", rng, "x", td, 720, sleep=waits.append, on_piece=lambda i, r: seen.append((i, bool(r[0]))))
    assert seen == [(0, True), (1, True), (2, True), (3, True)]
    # a different max height is a different file
    assert download.range_path(td, "x", 0, 10, 720) != download.range_path(td, "x", 0, 10, 1080)
download._run, download.download_range_func = real_run, real_range_func
# ---- vertical crop: geometry, per-shot planning, ffmpeg expression ----
import crop

assert crop.crop_size(1920, 1080) == (606, 1080) and crop.crop_size(1280, 720) == (404, 720)
assert crop.crop_size(1000, 1000) == (562, 1000) and crop.crop_size(720, 1280) == (720, 1280)
assert crop.crop_size(500, 1000) == (500, 888)                       # narrower than 9:16: keep the width
assert crop._main_face([], 320) is None
assert crop._main_face([(10, 10, 40, 40), (200, 10, 60, 60)], 320) == (200 + 30) / 320       # bigger wins
assert crop._main_face([(10, 10, 50, 50), (140, 10, 48, 48)], 320) == (140 + 24) / 320       # near-equal: the centred one

W, CW = 1920, 606
none = [(i / 3, None) for i in range(9)]
assert crop.plan_shot(none, 0, 3, W, CW) == ([(0, (W - CW) / 2)], False)  # no face: centre
still = [(i / 3, 1000 + (i % 2) * 10) for i in range(9)]
kf, used = crop.plan_shot(still, 0, 3, W, CW)
assert used and len(kf) == 1 and abs(kf[0][1] - (1005 - CW / 2)) < 10
spike = [(i / 3, 1000) for i in range(9)]
spike[4] = (4 / 3, 200)                                              # one wrong detection must not move the crop
assert abs(crop.plan_shot(spike, 0, 3, W, CW)[0][0][1] - (1000 - CW / 2)) < 1
edge = [(i / 3, 50) for i in range(9)]                               # face at the far left: crop stays inside the frame
assert crop.plan_shot(edge, 0, 3, W, CW)[0][0][1] == 0
walk = [(i / 3, 300 + i * 160) for i in range(19)]                   # 6 s, face crosses most of the frame
kf, used = crop.plan_shot(walk, 0, 6, W, CW)
assert used and len(kf) >= 4 and kf[0][0] == 0 and kf[-1][0] == 6
assert all(a[0] < b[0] for a, b in zip(kf, kf[1:])) and all(0 <= x <= W - CW for _, x in kf)
assert all(abs(b[1] - a[1]) / (b[0] - a[0]) <= crop.PAN_SPEED * CW * 1.01 for a, b in zip(kf, kf[1:])), "pan speed is capped"
assert kf[-1][1] > kf[0][1] + 300                                    # and it did follow the face to the right
plans = [(0, 2, [(0, 100.0)]), (2, 5, [(2, 200.0), (4, 400.0)]), (5, 6, [(5, 50.0)])]
assert [crop.x_at(plans, t) for t in (0, 1.99, 2, 3, 4.5, 5, 5.9)] == [100, 100, 200, 300, 400, 50, 50]
assert crop.x_expr(plans).count("if(") == 2 and crop.x_expr([(0, 3, [(0, 7.0)])]) == "7.0"

# ---- end to end with ffmpeg only (synthetic video, injected face track): shots, 9:16, panning, audio sync ----
import subprocess as sp
with tempfile.TemporaryDirectory() as td:
    src, outp = os.path.join(td, "src.mp4"), os.path.join(td, "out.mp4")
    ramp = lambda expr: f"nullsrc=s=640x360:r=25:d=3,geq=lum='{expr}':cb=128:cr=128"
    sp.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", ramp("X*255/W"), "-f", "lavfi", "-i", ramp("255-X*255/W"),
            "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", src], check=True)
    shots = crop.find_shots(src, 6.0)
    assert len(shots) == 2 and abs(shots[0][1] - 3.0) < 0.1, shots
    # fake detector: in shot 1 a face walks from the left edge to the right edge, in shot 2 there is none
    fake_faces = lambda p, w, h, d, seek=(): [(i / 3, 100 + i * 48 if i / 3 < 3 else None) for i in range(18)]
    info = crop.crop_clip(src, outp, "subject", faces=fake_faces)
    assert info == {"mode": "subject", "shots": 2, "face_shots": 1}, info
    assert "followed a face in 1" in crop.describe(info) and "centre in 1" in crop.describe(info)
    pj = lambda stream: sp.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "stream=width,height,duration,nb_frames",
                                "-of", "json", outp], capture_output=True, text=True, check=True).stdout
    v, a = _json.loads(pj("v:0"))["streams"][0], _json.loads(pj("a:0"))["streams"][0]
    assert (v["width"], v["height"]) == (202, 360), v                # 9:16 at the source height, no scaling
    assert abs(float(v["duration"]) - float(a["duration"])) < 0.1 and abs(float(v["duration"]) - 6) < 0.15, (v, a)
    assert abs(int(v["nb_frames"]) - 150) <= 1                       # every frame kept: audio and video stay in step

    def luma(t):  # mean brightness of the frame at t; the source is a left-to-right ramp, so this shows where the crop was
        raw = sp.run(["ffmpeg", "-loglevel", "error", "-ss", str(t), "-i", outp, "-frames:v", "1", "-vf", "format=gray",
                      "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        return sum(raw) / len(raw)
    assert luma(2.8) > luma(0.1) + 40, "crop panned right with the face"
    out2 = os.path.join(td, "center.mp4")
    assert crop.crop_clip(src, out2, "center")["mode"] == "center"
    # a time range of a local file: output length follows the range
    out3 = os.path.join(td, "range.mp4")
    crop.crop_clip(src, out3, "subject", start=1.0, end=5.0, faces=lambda p, w, h, d, seek=(): [(i / 3, None) for i in range(12)])
    assert abs(crop.probe(out3)[2] - 4.0) < 0.15

# ---- captions: partial results, 6-word copy rule, retries, short-clip follow-up, cache ----
import captions as cp
CAMP = {"name": "c", "hashtags": ["#dontoliver", "#nitrous"], "hashtags_max": 3}
reply = '{"results":[{"id":0,"captions":["a","b","c"],"hashtags":["x","#Nitrous","#fyp","#y"]},{"id":1,"captions":["d"],"hashtags":[]}]}'
got = cp._parse(reply, {0, 1, 2}, CAMP, {})
assert got[0]["hashtags"] == ["#dontoliver", "#nitrous", "#x"], got[0]  # required + room for 1, no #fyp, no dup
assert got[1]["captions"] == ["d"] and got[2]["captions"] == [], "short and missing clips are kept, not rejected"
assert cp._hashtags(["#a", "#b", "#c"], dict(CAMP, hashtags_max=9)) == ["#dontoliver", "#nitrous", "#a", "#b"]
assert cp._hashtags(["#fyp", "#a"], {"hashtags": ["#fyp"], "hashtags_max": 3}) == ["#fyp", "#a"]
lyric = "ok so I need you to stay here tonight"
assert cp._clean("I need you to stay", lyric) == "I need you to stay"          # 5 shared words: allowed
assert cp._clean("I need you to stay here", lyric) is None                      # 6 in a row: dropped
long = ("word " * 30).strip()
assert len(cp._clean(long, "")) < 100 and cp._clean("  ", "") is None
mixed = '{"results":[{"id":0,"captions":["ok","I need you to stay here tonight","fine","third"],"hashtags":[]}]}'
assert cp._parse(mixed, {0}, CAMP, {0: lyric})[0]["captions"] == ["ok", "fine", "third"]  # only the offender goes
try:
    cp._parse("no json at all", {0}, CAMP, {})
    raise SystemExit("no JSON must raise")
except ValueError:
    pass
assert cp._cap(3, {}) >= 2000 and "word for word" in cp.SYSTEM and cp.VERSION not in ("c1", "c2")

# provider retry: a bad reply is retried once on the same provider, then we fail over
replies = ["garbage", '{"results":[{"id":0,"captions":["a","b","c"],"hashtags":[]}]}']
real_call, cp._call = cp._call, lambda p, u, cfg, cap, system: replies.pop(0)
os.environ["PATH_KEY"] = "x"
try:
    pv = {"name": "p", "api_key_env": "PATH_KEY"}
    assert cp._batch([(0, "t")], [pv], set(), CAMP, {})[0]["captions"] == ["a", "b", "c"] and not replies
    replies[:] = ["garbage", "garbage", '{"results":[{"id":0,"captions":["z","y","x"],"hashtags":[]}]}']
    assert cp._batch([(0, "t")], [pv, dict(pv, name="q")], set(), CAMP, {})[0]["captions"] == ["z", "y", "x"]
finally:
    cp._call = real_call

# suggest: batches of 3, short clips re-asked alone, still-short clips kept, only complete ones cached
n_calls = []
def fake_cap_batch(items, providers, dead, campaign, cfg):
    n_calls.append([i for i, _ in items])
    full = len(n_calls) > 1  # first answer: clip 1 short; the follow-up and later batches are complete
    return {i: {"captions": ["x"] * (1 if (i == 1 and not full) else 3), "hashtags": ["#t"]} for i, _ in items}
real_cb, cp._batch = cp._batch, fake_cap_batch
cfg3 = {"pause_sec": 0, "caption_batch_size": 3}
try:
    with tempfile.TemporaryDirectory() as d:
        cpath, clips = _os.path.join(d, "c.json"), [{"text": f"t{i}"} for i in range(7)]
        r = cp.suggest(clips, CAMP, [], cfg3, cpath)
        assert n_calls == [[0, 1, 2], [1], [3, 4, 5], [6]] and all(len(x["captions"]) == 3 for x in r), n_calls
        cp.suggest(clips, CAMP, [], cfg3, cpath)
        assert len(n_calls) == 4, "second run is fully cached"
        cp.suggest(clips, dict(CAMP, tone="new"), [], cfg3, cpath)
        assert len(n_calls) > 4, "a changed campaign invalidates the cache"
        # a clip that stays short is returned short and NOT cached
        cp._batch = lambda items, *a: {i: {"captions": ["only"], "hashtags": []} for i, _ in items}
        p2 = _os.path.join(d, "c2.json")
        assert cp.suggest(clips[:1], CAMP, [], cfg3, p2)[0]["captions"] == ["only"] and _json.load(open(p2)) == {}
finally:
    cp._batch = real_cb
txt = cp.format_captions([("a.mp4", {"captions": ["best", "2", "3"], "hashtags": ["#t"]}), ("b.mp4", {"captions": [], "hashtags": []})], "# video: v | campaign: c")
assert txt.startswith("# video: v | campaign: c") and "b.mp4  [NO caption generated" in txt
assert "a.mp4\n  best\n  hashtags: #t" in txt and "\n  2" not in txt and "\n  3" not in txt   # one caption per clip: the best (first)
# repeat links: moments overlapping clips made earlier are skipped, the rest stay
rk = [{"start": 0, "end": 20}, {"start": 10, "end": 30}, {"start": 17, "end": 37}, {"start": 50, "end": 70}]
assert [c["start"] for c in s.unused(rk, [(0, 20)], 3)] == [17, 50] and s.unused(rk, [], 3) == rk
import telegram_bot as tb
assert tb.find_url("hey https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=5s ok").startswith("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
assert tb.find_url("https://youtu.be/dQw4w9WgXcQ") and tb.find_url("https://youtube.com/shorts/dQw4w9WgXcQ")
assert tb.find_url("hello") is None and tb.find_url("mail me@x.com/a") is None and tb.find_url("file:///c:/x.mp4") is None
assert all(tb.find_url(u) for u in ("https://www.twitch.tv/videos/123456789", "https://www.twitch.tv/somechan/clip/Fast-Slug_1?filter=clips",
                                     "https://clips.twitch.tv/FaintLightGull-x1", "hey https://m.twitch.tv/videos/1 ok"))
assert tb.find_url("twitch.tv/videos/2345678901?t=1h2m") == "https://twitch.tv/videos/2345678901?t=1h2m"   # pasted without https://
assert tb.find_url("www.twitch.tv/chan/video/55") and tb.find_url("https://www.twitch.tv/chan/videos/55") and tb.find_url("HTTPS://CLIPS.TWITCH.TV/AbC-1")
# any site is accepted, with or without https://, and sentence punctuation is not part of the link
assert tb.find_url("watch https://vimeo.com/76979871.") == "https://vimeo.com/76979871"
assert tb.find_url("www.tiktok.com/@a/video/1") == "https://www.tiktok.com/@a/video/1" and tb.find_url("kick.com/chan/videos/abc")
assert download.video_key({"id": "abc", "extractor_key": "Youtube"}, "u") == "abc"
g = lambda u: download.video_key({"id": "my video?", "extractor_key": "Generic"}, u)
assert g("https://a.com/1") != g("https://b.com/1") and g("https://a.com/1").startswith("my_video__")
assert tb.allowed_ids("1, 22;333,x") == {1, 22, 333} and tb.allowed_ids(None) == set()
assert tb.is_authorized(22, "1,22") and not tb.is_authorized(5, "1,22") and not tb.is_authorized(5, "")
assert tb.allowed_ids(" 111111111 , 222222222 ") == {111111111, 222222222}   # several IDs, spaces ignored
assert tb.is_authorized(222222222, "111111111, 222222222") and tb.is_authorized(111111111, "111111111,222222222")
assert not tb.is_authorized(333333333, "111111111,222222222") and not tb.is_authorized(1, None)
assert cp.auto_campaign("Don Toliver - Nitrous (Official Film)", "campaigns")["name"] == "don-toliver-nitrous"
assert cp.auto_campaign("Erykah Badu and The Alchemist | The Ebro Show", "campaigns")["name"] == "general"
assert cp.GENERAL["hashtags"] == [] and not cp.auto_campaign("", "campaigns")["hashtags"]
assert tb.parse_captions("# video: v | campaign: c\n\na.mp4\n  1. x\n  hashtags: #t\n\n")["a.mp4"] == "1. x\nhashtags: #t"
assert tb.failure_text(["x", "error: rate limit hit", "done"]) == "error: rate limit hit"
# the caption drawn on the video: emoji and ASS control characters removed, drive colon escaped for ffmpeg
import tempfile, crop
with tempfile.TemporaryDirectory() as d:
    flt = crop.caption_filter("Wild {\\b1} shout \U0001F384\nnow", os.path.join(d, "a.mp4"), 404, 720)
    ass = open(os.path.join(d, "a.ass"), encoding="utf-8").read()
    assert ass.rstrip().endswith(",Cap,Wild b1 shout now"), ass
    assert flt.startswith("ass=filename='") and "\\" not in flt.replace("\\:", ""), flt
print("ok")
