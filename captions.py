"""TikTok caption suggestions per clip: batched, provider failover (reuses select_clips), cached."""
import glob
import hashlib
import json
import os
import re
import time

from select_clips import _Unusable, _call, _extract_results

VERSION = "c4"  # bump when the prompt or filtering changes so cached captions are invalidated
GENERIC = {"#fyp", "#foryou", "#foryoupage", "#viral", "#trend", "#trending", "#vibes", "#tiktok", "#explore"}

SYSTEM = """You write TikTok caption options for short clips. You get a campaign (context, language, tone, rules, required hashtags)
and clips, each with the transcript of what is said in it (auto-generated, may contain mishearings).
For each clip write exactly 3 caption options, each under 100 characters, with no hashtags inside them.
Style:
- Short and punchy. Vary the 3 options: one a question, one a reaction, one a short teaser.
- Put the single BEST option first: the one most likely to make people stop and watch while staying true to the clip. Only the first is posted.
- You may mention that it is from the film and name the artist, as the campaign context allows.
- Do NOT copy lyrics or lines from the transcript word for word; paraphrase or react instead.
Truthfulness:
- Do NOT invent a story, claim, meaning, name, date or number that the transcript does not clearly support. Use the campaign context only for what it states.
- Never misrepresent what is said or put words in anyone's mouth.
- If the clip is unclear, write safe neutral captions (a question or a reaction) that claim nothing.
- Avoid dark, mocking or misleading wording. Follow every campaign rule, the language and the tone.
Hashtags: give at most 2 specific, relevant hashtags per clip (starting with #). No generic tags such as #fyp, #viral, #trend, #vibes. Required campaign hashtags are added for you.
Reply with ONLY JSON, no prose:
{"results":[{"id":<int>,"captions":["<a>","<b>","<c>"],"hashtags":["#x"]}]}
Return exactly one result per input clip."""


GENERAL = {  # used when no campaign matches the video: captions come only from what each clip says
    "name": "general",
    "context": "A clip from a longer video. Caption only what the clip itself says. Do not name any artist, film, brand or person unless the clip text does.",
    "language": "English", "hashtags": [], "hashtags_max": 2, "tone": "short, engaging, safe",
    "rules": ["English only", "No false claims or unverifiable info", "Nothing that makes anyone look bad"],
}


def auto_campaign(label, folder):
    """The campaign whose "keywords" appear in the video's title/channel/tags (label), else GENERAL.
    shortcut: plain substring match on the label; add keywords to a campaign file if it is not picked."""
    low, best = label.lower(), (0, GENERAL)
    for p in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(p, encoding="utf-8") as f:
            c = json.load(f)
        hits = sum(low.count(k.lower()) for k in c.get("keywords", []))
        if hits > best[0]:
            best = (hits, c)
    return best[1]


def _key(campaign, text):
    return hashlib.sha1((VERSION + json.dumps(campaign, sort_keys=True) + text).encode()).hexdigest()


def _words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def _copies(caption, transcript, n=6):
    """True if the caption repeats n or more words in a row from the transcript."""
    w = _words(transcript)
    grams = {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    c = _words(caption)
    return any(tuple(c[i:i + n]) in grams for i in range(len(c) - n + 1))


def _hashtags(model_tags, campaign):
    req = campaign["hashtags"]
    seen = {h.lower() for h in req} | GENERIC  # generic tags only come in if the campaign requires them
    extra = []
    for h in model_tags:
        h = h if h.startswith("#") else "#" + h
        if h.lower() not in seen:
            seen.add(h.lower())
            extra.append(h)
    room = max(0, min(2, campaign.get("hashtags_max", 3) - len(req)))
    return list(req) + extra[:room]


def _clean(caption, transcript):
    """Trim to <100 chars at a word boundary; None if empty or lifted (6+ words in a row) from the transcript."""
    c = caption.strip()
    if len(c) >= 100:
        c = c[:99].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return None if not c or _copies(c, transcript) else c


def _parse(text, ids, campaign, texts):
    """{id: {"captions": [valid ones, 0-3], "hashtags": [...]}}. Short or missing clips are kept as they are;
    only a reply with no usable JSON raises."""
    out = {i: {"captions": [], "hashtags": _hashtags([], campaign)} for i in ids}
    for d in _extract_results(text):
        i = int(d["id"])
        if i in out:
            caps = [c for c in (_clean(str(c), texts.get(i, "")) for c in d.get("captions", [])) if c]
            out[i] = {"captions": caps[:3], "hashtags": _hashtags(map(str, d.get("hashtags", [])), campaign)}
    return out


def _cap(n, cfg):
    """max_tokens for n clips: the JSON answer plus headroom for the reasoning model's thinking."""
    return 250 * n + cfg.get("caption_reasoning_tokens", 1500)


def _batch(items, providers, dead, campaign, cfg):
    """items: [(id, transcript)]. Retries once on the same provider after a bad reply, then fails over."""
    user = f"Campaign context: {campaign.get('context', '')}\n" + json.dumps(
        {"campaign": campaign, "clips": [{"id": i, "transcript": t} for i, t in items]})
    ids, texts, errors = {i for i, _ in items}, dict(items), []
    for p in providers:
        if p["name"] in dead:
            continue
        if not os.environ.get(p["api_key_env"]):
            dead.add(p["name"])
            errors.append(f"{p['name']}: {p['api_key_env']} not set")
            continue
        for attempt in (1, 2):
            try:
                cap = min(p.get("max_tokens", 4000), _cap(len(items), cfg))
                return _parse(_call(p, user, cfg, cap, SYSTEM), ids, campaign, texts)
            except _Unusable as e:
                dead.add(p["name"])
                errors.append(f"{p['name']}: {e}")
                break
            except Exception as e:  # no JSON, cut-off reply, 5xx, retries used up
                errors.append(f"{p['name']}: {type(e).__name__}: {e}")
                if attempt == 1 and isinstance(e, ValueError):
                    print(f"  {errors[-1][:200]}\n  retrying {p['name']} once")
                    continue
                break
        print(f"  {errors[-1][:300]}\n  failing over")
    raise RuntimeError("all providers failed:\n  " + "\n  ".join(errors or ["no providers left"]))


def _pause(n, cfg):
    """Seconds to wait before the next request so tokens-per-minute stays under the limit."""
    tpm = cfg.get("tpm_limit")
    return max(cfg.get("pause_sec", 4), (1000 + _cap(n, cfg)) / tpm * 60 if tpm else 0)


def suggest(clips, campaign, providers, cfg, cache_path):
    """clips: [{"text": transcript}]. Returns one {"captions","hashtags"} per clip, in order; a clip may have
    fewer than 3 captions. Only complete clips are cached, so a re-run retries the short ones."""
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
    keys = [_key(campaign, c["text"]) for c in clips]
    todo = [(n, c["text"]) for n, (c, k) in enumerate(zip(clips, keys)) if k not in cache]
    size, dead, got, first = cfg.get("caption_batch_size", 3), set(), {}, True

    def ask(items):
        nonlocal first
        if not first:
            time.sleep(_pause(len(items), cfg))
        first = False
        res = _batch(items, providers, dead, campaign, cfg)
        for n, r in res.items():  # keep whichever answer has more captions
            if len(r["captions"]) > len(got.get(n, {"captions": []})["captions"]):
                got[n] = r

    for b in range(0, len(todo), size):
        print(f"captions: batch {b // size + 1}/{-(-len(todo) // size)} ({len(todo[b:b + size])} clips)")
        ask(todo[b:b + size])
        short = [(n, t) for n, t in todo[b:b + size] if len(got[n]["captions"]) < 3]
        if short:
            print(f"captions: {len(short)} clip(s) came back short, asking again for just those")
            try:
                ask(short)
            except RuntimeError as e:
                print(f"  follow-up failed, keeping what we have: {str(e)[:200]}")
        for n, _ in todo[b:b + size]:
            if len(got[n]["captions"]) == 3:
                cache[keys[n]] = got[n]
        with open(cache_path, "w", encoding="utf-8") as f:  # saved per batch so a re-run resumes
            json.dump(cache, f, ensure_ascii=False)
    return [cache[k] if k in cache else got[n] for n, k in enumerate(keys)]


def format_captions(entries, header):
    """entries: [(clip filename, {"captions","hashtags"})] -> text for captions.txt"""
    lines = [header, ""]
    for name, r in entries:
        lines.append(name + ("" if r["captions"] else "  [NO caption generated: re-run to retry]"))
        lines += [f"  {r['captions'][0]}"] if r["captions"] else []  # the model lists its best caption first
        lines += ([f"  hashtags: {' '.join(r['hashtags'])}"] if r["hashtags"] else []) + [""]
    return "\n".join(lines)

