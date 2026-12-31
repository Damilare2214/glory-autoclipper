"""Telegram front end for the clipper. Long polling, one job at a time.  python telegram_bot.py
.env: TELEGRAM_BOT_TOKEN, ALLOWED_USER_IDS (comma separated), GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY"""
import asyncio
import glob
import json
import os
import re
import subprocess
import sys
import time

from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, ".env"))

MAX_UPLOAD = 50 * 1024 * 1024  # Telegram bot API upload limit
# any web link (yt-dlp decides whether it can read it); "site.com/path" without https:// too, people paste from the address bar
URL = re.compile(r"(?:https?://|(?<![\w.@/:-])(?:[\w-]+\.)+[a-z]{2,}/)\S+", re.I)
PROGRESS = (  # (stdout prefix, message to send)
    ("pass 1 (audio)", "Downloading audio..."),
    ("transcribing", "Transcribing..."),
    ("selecting clips", "Scoring moments..."),
    ("pass 2", "Cutting clips..."),
    ("captions:", "Writing captions..."),
)
HELP = ("Send me a video link (YouTube, Twitch and most other sites) and I'll cut it into clips, each with its caption written on the video, sent as soon as it is ready.\n"
        "Send the same link again for NEW clips (moments already used are skipped).\n"
        "/campaign NAME - force a caption campaign (no name: list them). Default: auto, picked from each video's title\n"
        "/clips N - number of clips\n/status - is a job running\n/cancel - stop the running job\n\n"
        "Only clip videos you own or have permission to clip.")

state = {"campaign": None, "clips": None, "job": None}  # job: {"proc", "cancelled"} while running


def find_url(text):
    m = URL.search(text or "")
    if not m:
        return None
    url = m.group(0).rstrip(".,;:!?)]}>\"'")
    return url if url.lower().startswith("http") else "https://" + url


def allowed_ids(raw):
    return {int(x) for x in (raw or "").replace(";", ",").split(",") if x.strip().lstrip("-").isdigit()}


def is_authorized(user_id, raw=None):
    return user_id in allowed_ids(os.environ.get("ALLOWED_USER_IDS") if raw is None else raw)


def campaigns():
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(HERE, "campaigns", "*.json")))


def parse_captions(report):
    """captions.txt text -> {clip filename: caption text with options and hashtags}"""
    out = {}
    for block in re.split(r"\n\s*\n", report):
        lines = [l for l in block.strip().splitlines() if not l.startswith("# video")]
        if lines and ".mp4" in lines[0]:
            out[lines[0].split()[0]] = "\n".join(l.strip() for l in lines[1:])
    return out


def failure_text(lines):
    """Short readable reason from the subprocess output, never a traceback."""
    for l in reversed(lines):
        if l.startswith("error:") or "failed" in l.lower() or "rate" in l.lower():
            return l[:400]
    return (lines[-1] if lines else "no output")[:400]


def guarded(fn):
    async def wrapper(update, context):
        user = update.effective_user
        if not is_authorized(user.id):
            print(f"unauthorized attempt: id={user.id} name={user.full_name!r} text={(update.message.text or '')[:60]!r}")
            await update.message.reply_text(f"Not authorized. Your Telegram ID is {user.id}")
            return
        await fn(update, context)
    return wrapper


@guarded
async def start(update, context):
    await update.message.reply_text(HELP)


@guarded
async def campaign_cmd(update, context):
    names = campaigns()
    if not context.args:
        cur = state["campaign"] or "auto (picked from each video's title)"
        await update.message.reply_text(f"Active: {cur}\nAvailable: {', '.join(names) or 'none'}")
    elif context.args[0] in names:
        state["campaign"] = context.args[0]
        await update.message.reply_text(f"Campaign set to {state['campaign']}")
    else:
        await update.message.reply_text(f"No campaign '{context.args[0]}'. Available: {', '.join(names) or 'none'}")


@guarded
async def clips_cmd(update, context):
    if context.args and context.args[0].isdigit() and int(context.args[0]) >= 1:
        state["clips"] = int(context.args[0])
        await update.message.reply_text(f"Clips set to {state['clips']}")
    else:
        await update.message.reply_text(f"Usage: /clips N (now: {state['clips'] or 'config default'})")


@guarded
async def status_cmd(update, context):
    await update.message.reply_text("A job is running." if state["job"] else "Idle.")


def kill_tree(proc):
    if sys.platform == "win32":  # terminate() would leave ffmpeg/yt-dlp children running
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.terminate()


@guarded
async def cancel_cmd(update, context):
    job = state["job"]
    if not job:
        await update.message.reply_text("Nothing is running.")
        return
    job["cancelled"] = True
    if job["proc"]:
        kill_tree(job["proc"])
    await update.message.reply_text("Cancelling...")


def read_caps(started):
    """{clip filename: caption text} from this run's captions.txt ({} if there is none yet)."""
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cap_path = os.path.join(HERE, json.load(f)["clips_dir"], "captions.txt")
    if os.path.exists(cap_path) and os.path.getmtime(cap_path) >= started:
        with open(cap_path, encoding="utf-8") as f:
            return parse_captions(f.read())
    return {}


async def send_clip(msg, path, caps):
    """Send one clip (its caption is drawn on it) with just the hashtags as text. True if it went out; a failure never stops the others."""
    lines = (caps.get(os.path.basename(path)) or "").splitlines()
    text = "\n".join(l.split("hashtags:", 1)[1].strip() for l in lines if l.strip().startswith("hashtags:"))[:1000]
    try:
        if os.path.getsize(path) > MAX_UPLOAD:
            await msg.reply_text(f"A clip is over Telegram's 50 MB limit. File: {path}\n{text}"[:4000])
            return False
        with open(path, "rb") as v:
            await msg.reply_video(v, caption=text or None, supports_streaming=True)
        return True
    except Exception as e:
        await msg.reply_text(f"A clip could not be sent ({type(e).__name__}). File: {path}"[:4000])
        return False


async def send_results(msg, started, stats):
    """After the job: send whatever was not already sent live (stats: {"tried": set of paths, "sent": count})."""
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        clips_dir = os.path.join(HERE, json.load(f)["clips_dir"])
    metas = [p for p in glob.glob(os.path.join(clips_dir, "*.json")) if os.path.getmtime(p) >= started]
    if not metas:
        await msg.reply_text("Finished, but no clips were produced." if not stats["tried"] else f"Done: {stats['sent']} clips sent.")
        return
    with open(max(metas, key=os.path.getmtime), encoding="utf-8") as f:
        files = [os.path.abspath(os.path.join(HERE, m["file"])) for m in json.load(f)]
    caps = read_caps(started)
    for path in files:
        if path not in stats["tried"]:
            stats["sent"] += await send_clip(msg, path, caps)
    await msg.reply_text(f"Done: {stats['sent']} of {len(files)} clips sent."
                         + ("" if caps else "\nNo suggested captions this time (the caption step failed). Send the link again to retry (it reuses the finished work)."))


@guarded
async def on_text(update, context):
    msg = update.message
    url = find_url(msg.text)
    if not url:
        await msg.reply_text("Send me a video link (or /start for help).")
        return
    if state["job"]:
        await msg.reply_text("Busy with another job. /status or /cancel.")
        return
    cmd = [sys.executable, "-u", "clipper.py", url, "--vertical", "--best-available"]
    if state["clips"]:
        cmd += ["--clips", str(state["clips"])]
    cmd += ["--campaign", state["campaign"] or "auto"]  # auto: matching campaign, else captions from the clip text only
    started = time.time() - 1
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    state["job"] = job = {"proc": None, "cancelled": False}  # claimed before any await, so a second link can't start a second job
    proc = None
    try:
        # limit: yt-dlp progress uses \r, so a long download is one huge "line"; the 64 KB default raised and killed the handler
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=HERE, env=env, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.STDOUT, limit=1 << 24)
        job["proc"] = proc
        await msg.reply_text("Started. Downloading audio...")
        lines, last = [], "Downloading audio..."
        stats = {"tried": set(), "sent": 0}
        async for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            print(line)
            lines.append(line)
            if line.startswith("ready: "):  # a clip was just cut: send it now, with its captions, don't wait for the rest
                path = os.path.abspath(os.path.join(HERE, line[7:]))
                stats["tried"].add(path)
                stats["sent"] += await send_clip(msg, path, read_caps(started))
            for prefix, text in PROGRESS:
                if line.startswith(prefix) and text != last:
                    last = text
                    await msg.reply_text(text)
        await proc.wait()
        if job["cancelled"]:
            await msg.reply_text("Job cancelled.")
        elif proc.returncode != 0:
            await msg.reply_text(f"Job failed: {failure_text(lines)}")
            # exit 1 with some clips cut is a partial failure: still send what exists
            if any(l.startswith("[") for l in lines):
                await send_results(msg, started, stats)
        else:
            await send_results(msg, started, stats)
    except Exception as e:
        await msg.reply_text(f"Job error: {type(e).__name__}: {e}"[:500])
    finally:
        if proc and proc.returncode is None:  # the handler died but the clipper did not: never leave it running unseen
            kill_tree(proc)
        state["job"] = None


def main():
    from telegram import Update
    from telegram.ext import Application, CommandHandler, MessageHandler, TypeHandler, filters
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        sys.exit("error: TELEGRAM_BOT_TOKEN not set in .env")
    import socket
    lock = socket.socket()  # held until this process dies: a second copy fails here instead of fighting over the token
    try:
        lock.bind(("127.0.0.1", 47913))
    except OSError:
        print("The bot is already running in another window. Close that one first, or just use it.")
        sys.exit(3)
    app = (Application.builder().token(token).concurrent_updates(True)  # so /cancel works mid-job
           .read_timeout(120).write_timeout(300).build())

    async def on_error(update, context):  # network blips are retried by the library; just say so instead of crashing
        print(f"telegram error (continuing): {type(context.error).__name__}: {context.error}"[:300])
    app.add_error_handler(on_error)

    async def log_update(update, context):  # one line per incoming message, so "it did not answer" can be traced
        u, m = update.effective_user, update.effective_message
        with open(os.path.join(HERE, "bot_activity.log"), "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} from={u.id if u else None} text={((m.text or '') if m else '')[:60]!r}\n")
    app.add_handler(TypeHandler(Update, log_update), group=-1)
    for name, fn in (("start", start), ("help", start), ("campaign", campaign_cmd), ("clips", clips_cmd),
                     ("status", status_cmd), ("cancel", cancel_cmd)):
        app.add_handler(CommandHandler(name, fn))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(MessageHandler(filters.ALL & ~filters.TEXT, start))  # non-text from strangers still gets the one reply
    print("bot running (Ctrl+C to stop)")
    app.run_polling(bootstrap_retries=-1)  # no internet when it starts: keep trying instead of exiting


if __name__ == "__main__":
    main()
