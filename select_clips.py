"""Pick the best short clips: sentence-aligned candidates (A), LLM scoring with failover + cache (B)."""
import hashlib
import json
import os
import random
import re
import time

from openai import AuthenticationError, NotFoundError, OpenAI, PermissionDeniedError, RateLimitError

PROMPT_VERSION = "v4"  # bump when the prompt/criteria change so cached scores are invalidated
_SENT_END = re.compile(r"[.!?][\"')\]]*$")

SYSTEM = """You pick short-form social clips (TikTok/Reels/Shorts) from an AUTO-GENERATED transcript of a long video.
The transcript has no speaker labels and may be an interview, podcast, stream, or a conversation with several speakers.
Infer who is speaking and what is going on from context. Ignore transcription errors, misheard words and missing punctuation.

Score each clip 0-100 for how well it would work as a standalone short.
Reward (a clip can combine several):
- A question followed by a strong answer. Treat the question and answer as ONE unit.
- A funny moment or a reaction.
- A story with a beginning and an end.
- A bold opinion or hot take.
- A revelation or surprising fact about the person.
- An emotional moment.
- A quotable one-liner.
Also consider the hook: the first 3 seconds (given as "hook") should make someone keep watching.
"Self-contained" means it can be understood with at most ONE line of context. It does not have to stand completely alone.
Length is NOT a quality factor: a tight 10-15 second moment with a clear point should score as high as a longer one. Several clips may be different-length windows of the same moment: prefer the shortest window that still contains the WHOLE moment, scoring a longer one lower for padding and a shorter one lower if it cuts the moment off.
Penalize: starting mid-thought, crosstalk, logistics and small talk, dead air, filler, sponsor reads, and anything that needs a lot of earlier context.

Calibration: 80+ post as-is; 60-79 good; 40-59 okay but flawed; below 40 weak. Use the whole range and separate the best clips from the rest.
Reply with ONLY JSON, no prose:
{"results":[{"id":<int>,"score":<0-100>,"reason":"<one sentence>","title":"<catchy title, max 8 words>"}]}
Return exactly one result per input clip."""


# ---------- Step A: candidates ----------

def build_sentences(words, gap=1.0):
    """Group words into units that end at terminal punctuation or at a pause of >= `gap` seconds.
    A pause is a likely speaker or topic change, so the unit after it is flagged `pause_before`.
    shortcut: abbreviations like "Dr." split a unit, and a pause can split mid-sentence; fine for clip edges."""
    out, cur = [], []
    for w in words:
        if cur and w["start"] - cur[-1]["end"] >= gap:
            out.append(cur)
            cur = []
        cur.append(w)
        if _SENT_END.search(w["word"]):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    units = [{"start": s[0]["start"], "end": s[-1]["end"], "words": s} for s in out]
    for i, u in enumerate(units):
        u["pause_before"] = i == 0 or u["start"] - units[i - 1]["end"] >= gap
    return units


def _even(items, n):
    """Keep at most n time-ordered items (each with a "start"), spread evenly in time: one per time slice."""
    if len(items) <= n:
        return items
    t0 = items[0]["start"]
    width = ((items[-1]["start"] - t0) / n) or 1
    out = {}
    for it in items:
        out.setdefault(min(int((it["start"] - t0) / width), n - 1), it)
    return list(out.values())


def build_candidates(sents, lo, hi, max_n, min_gap=None):
    """One candidate per distinct moment. A moment starts at a pause (a likely speaker or topic change) and
    runs to the unit end whose length is closest to the middle of [lo, hi]. A start closer than `min_gap`
    seconds (default lo/2) to one already kept is skipped, because its window would be a near-duplicate.
    More than max_n pause moments are thinned evenly in time; fewer are topped up with ordinary sentence
    starts, also evenly in time."""
    min_gap = lo / 2 if min_gap is None else min_gap
    mid, moments = (lo + hi) / 2, []
    for i, a in enumerate(sents):
        ok = []
        for j in range(i, len(sents)):
            d = sents[j]["end"] - a["start"]
            if d > hi:
                break
            if d >= lo:
                ok.append(j)
        if ok:
            j = min(ok, key=lambda j: abs(sents[j]["end"] - a["start"] - mid))
            ws = [w for s in sents[i:j + 1] for w in s["words"]]
            moments.append({
                "start": a["start"], "end": sents[j]["end"], "pause_start": a["pause_before"],
                "text": " ".join(w["word"] for w in ws),
                "hook": " ".join(w["word"] for w in ws if w["start"] < a["start"] + 3),
            })

    def spaced(pool, taken):  # greedy, in time order: keep a start only if >= min_gap from every kept start
        starts, kept = list(taken), []
        for m in pool:
            if all(abs(m["start"] - x) >= min_gap for x in starts):
                kept.append(m)
                starts.append(m["start"])
        return kept

    cands = _even(spaced([m for m in moments if m["pause_start"]], []), max_n)
    if len(cands) < max_n:
        rest = spaced([m for m in moments if not m["pause_start"]], [m["start"] for m in cands])
        cands = sorted(cands + _even(rest, max_n - len(cands)), key=lambda m: m["start"])
    for n, c in enumerate(cands):
        c["id"] = n
        c["key"] = hashlib.sha1((PROMPT_VERSION + c["text"]).encode()).hexdigest()
    return cands


# ---------- Step B: scoring ----------

class ScoringIncomplete(RuntimeError):
    pass


class _Unusable(Exception):
    """This provider can't serve us for the rest of the run (quota exhausted, bad key, unknown model, request too big)."""


def _extract_results(text):
    """Find the first JSON value in the reply that is a list of {"id":...} objects (or {"results": [...]}),
    ignoring any prose, reasoning text, or code fences around it."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", text or ""):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        data = obj.get("results") if isinstance(obj, dict) else obj
        if isinstance(data, list) and data and all(isinstance(d, dict) and "id" in d for d in data):
            return data
    raise ValueError("no JSON results found in reply")


def _parse(text, ids):
    data = _extract_results(text)
    out = {int(d["id"]): {"score": max(0.0, min(100.0, float(d["score"]))),
                          "reason": str(d["reason"]), "title": str(d["title"])} for d in data}
    if not ids <= out.keys():
        raise ValueError(f"response missing ids {sorted(ids - out.keys())}")
    return out


def _secs(text):
    """'7m12s' -> 432.0, '1.35s' -> 1.35, '850ms' -> 0.85"""
    unit = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
    return sum(float(n) * unit[u] for n, u in re.findall(r"([\d.]+)(ms|h|m|s)", text))


def _rate_info(e):
    """(message, seconds to wait or None, request_is_bigger_than_the_limit, raw retry-after header)"""
    msg = str(getattr(e, "message", None) or e)
    ra = (getattr(getattr(e, "response", None), "headers", None) or {}).get("retry-after")
    wait = float(ra) if ra and re.fullmatch(r"[\d.]+", ra) else None
    if wait is None and (m := re.search(r"try again in ([\dhms.]+)", msg)):
        wait = _secs(m.group(1))
    m = re.search(r"Limit (\d+), Used \d+, Requested (\d+)", msg)  # Groq's wording; waiting can't fix this one
    return msg, wait, bool(m and int(m.group(2)) > int(m.group(1))), ra


def _call(p, user, cfg, max_tokens=None, system=SYSTEM):
    client = OpenAI(base_url=p["base_url"], api_key=os.environ[p["api_key_env"]], max_retries=0, timeout=90)
    attempts, max_wait = cfg.get("max_retries", 6), cfg.get("max_wait_sec", 90)
    for a in range(attempts):
        try:
            r = client.chat.completions.create(
                model=p["model"], temperature=0.2, max_tokens=max_tokens or p.get("max_tokens", 4000),
                extra_body=p.get("extra_body"),
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            if r.choices[0].finish_reason == "length":
                raise ValueError("reply cut off at max_tokens")
            return r.choices[0].message.content
        except RateLimitError as e:
            msg, wait, too_big, ra = _rate_info(e)
            print(f"  429 from {p['name']} (retry-after={ra}): {msg[:400]}")
            if too_big:
                raise _Unusable("one request is bigger than the limit; lower clip.batch_size or the provider's max_tokens") from e
            wait = (wait if wait is not None else 5 * 2 ** a) + 1
            if wait > max_wait:
                raise _Unusable(f"rate limited, would need to wait {wait:.0f}s (quota probably used up)") from e
            if a == attempts - 1:
                raise
            print(f"  waiting {wait:.0f}s, then retrying ({a + 1}/{attempts - 1})")
            time.sleep(wait)
        except (AuthenticationError, PermissionDeniedError, NotFoundError) as e:
            raise _Unusable(f"{type(e).__name__}: {e}") from e


def _payload(batch):
    return json.dumps([{"id": c["id"], "hook": c["hook"], "text": c["text"]} for c in batch])


def _out_cap(n, cfg):
    """max_tokens for a batch of n: the JSON answer plus headroom for a reasoning model's thinking.
    Providers count the requested max_tokens against tokens-per-minute, so don't ask for more than needed."""
    return int(cfg.get("out_tokens_per_candidate", 55) * n + cfg.get("reasoning_tokens", 300))


def _est_tokens(batch, cfg):
    """Rough request size (chars/4): system prompt + candidates + max_tokens."""
    return (len(SYSTEM) + len(_payload(batch))) / 4 + _out_cap(len(batch), cfg)


def _plan_batches(todo, cfg):
    """Pack candidates into batches of at most clip.batch_size that each stay under request_token_budget."""
    cap, budget = cfg.get("batch_size", 12), cfg.get("request_token_budget", 3000)
    batches, cur = [], []
    for c in todo:
        if cur and (len(cur) + 1 > cap or _est_tokens(cur + [c], cfg) > budget):
            batches.append(cur)
            cur = []
        cur.append(c)
    return batches + ([cur] if cur else [])


def _score_batch(batch, providers, dead, cfg):
    user = _payload(batch)
    ids = {c["id"] for c in batch}
    errors = []
    for p in providers:
        if p["name"] in dead:
            continue
        if not os.environ.get(p["api_key_env"]):
            dead.add(p["name"])
            errors.append(f"{p['name']}: {p['api_key_env']} not set")
            continue
        try:
            return _parse(_call(p, user, cfg, min(p.get("max_tokens", 4000), _out_cap(len(batch), cfg))), ids), p["name"]
        except _Unusable as e:
            dead.add(p["name"])  # don't try it again this run
            errors.append(f"{p['name']}: {e}")
        except Exception as e:  # retries used up, bad JSON, cut-off reply, 5xx: try the next provider for this batch only
            errors.append(f"{p['name']}: {type(e).__name__}: {e}")
        print(f"  {errors[-1][:300]}\n  failing over")
    raise RuntimeError("all providers failed:\n  " + "\n  ".join(errors or ["no providers left (all unusable this run)"]))


def score_candidates(cands, providers, cfg, cache_path):
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    todo = [c for c in cands if c["key"] not in cache]
    batches = _plan_batches(todo, cfg)
    tpm = cfg.get("tpm_limit")  # tokens per minute allowed by the provider; None = just use pause_sec
    pauses = [max(cfg.get("pause_sec", 3), _est_tokens(b, cfg) / tpm * 60 if tpm else 0) for b in batches]
    if batches:
        mins = (sum(pauses[:-1]) + len(batches) * cfg.get("est_call_sec", 5)) / 60
        print(f"scoring plan: {len(cands) - len(todo)} cached, {len(todo)} to score in {len(batches)} batches "
              f"(~{len(todo) / len(batches):.0f} each, up to ~{max(_est_tokens(b, cfg) for b in batches):.0f} tokens "
              f"per request); about {mins:.1f} min" + (f" at {tpm} tokens/min" if tpm else ""))
    dead = set()
    for k, batch in enumerate(batches, 1):
        print(f"batch {k}/{len(batches)}: scoring {len(batch)} candidates")
        try:
            res, used = _score_batch(batch, providers, dead, cfg)
        except RuntimeError as e:
            done = sum(c["key"] in cache for c in cands)
            raise ScoringIncomplete(f"scoring incomplete: {done} of {len(cands)} candidates scored. "
                                    f"Scores are saved; re-run the same command to continue.\n  {e}") from e
        for c in batch:
            cache[c["key"]] = res[c["id"]]
        with open(cache_path, "w", encoding="utf-8") as f:  # saved per batch so a re-run resumes
            json.dump(cache, f)
        print(f"batch {k}/{len(batches)} done via {used} ({sum(c['key'] in cache for c in cands)}/{len(cands)} scored)")
        if k < len(batches):
            time.sleep(pauses[k - 1])  # stay under requests- and tokens-per-minute
    return cache


# ---------- Selection ----------

def _pick(ranked, min_score, top_n, max_overlap, picks=()):
    """Add clips from `ranked` (best first) to `picks` until top_n. Two clips may share at most max_overlap
    seconds, so windows of the same moment never both get picked."""
    picks = list(picks)
    for c in ranked:
        if len(picks) >= top_n:
            break
        if c["score"] >= min_score and not any(c is p for p in picks) and all(
                min(c["end"], p["end"]) - max(c["start"], p["start"]) <= max_overlap for p in picks):
            picks.append(c)
    return picks


def unused(ranked, used, max_overlap):
    """`ranked` without moments that overlap a clip made on an earlier run by more than max_overlap seconds."""
    return [c for c in ranked if all(min(c["end"], e) - max(c["start"], s) <= max_overlap for s, e in used)]


def select_clips(words, cfg, providers, work_dir, stem, best_available=False, used=()):
    """used: [(start, end)] of clips already made from this video; they and their neighbours are skipped, so
    sending the same link again gives new clips. The candidate pool grows with it so fresh moments remain."""
    sents = build_sentences(words, cfg.get("split_gap_sec", 1.0))
    cands = build_candidates(sents, cfg["min_sec"], cfg["max_sec"], cfg["max_candidates"] + 5 * len(used),
                             cfg.get("min_start_gap_sec"))
    if not cands:
        span = sents[-1]["end"] - sents[0]["start"] if sents else 0
        raise RuntimeError(f"no candidate clips: transcript has {len(words)} words / {len(sents)} sentences "
                           f"spanning {span:.1f}s, but clips need {cfg['min_sec']}-{cfg['max_sec']}s of "
                           "speech. Use a longer video or lower clip.min_sec.")
    cache = score_candidates(cands, providers, cfg, os.path.join(work_dir, f"{stem}.scores.json"))
    ranked = sorted(({**c, **cache[c["key"]]} for c in cands), key=lambda c: -c["score"])
    ov = cfg.get("max_overlap_sec", 3)
    ranked = unused(ranked, used, ov)
    if not ranked:
        raise RuntimeError("every moment of this video has already been used for earlier clips. "
                           "Nothing new is left to cut from it.")
    picks = _pick(ranked, cfg["min_score"], cfg["top_n"], ov)
    if not picks and not best_available:
        raise RuntimeError(f"scoring complete ({len(cands)} of {len(cands)} candidates), but the best clip scored "
                           f"{ranked[0]['score']:.0f}, below clip.min_score {cfg['min_score']}. Re-run with "
                           "--best-available to output the top clips anyway, or lower min_score.")
    if best_available and len(picks) < cfg["top_n"]:  # clips that passed come first, then the next best
        passed = len(picks)
        picks = _pick(ranked, 0, cfg["top_n"], ov, picks)
        print(f"--best-available: {passed} clips reached min_score {cfg['min_score']}, "
              f"added {len(picks) - passed} below it to fill up to {cfg['top_n']}")
    return picks
