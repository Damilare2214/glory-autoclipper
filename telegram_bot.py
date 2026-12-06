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
YT = re.compile(r"https?://(?:(?:www\.|m\.|music\.)?youtube\.com/(?:watch\?\S*?v=|shorts/|live/|embed/)|youtu\.be/)[\w-]{11}\S*")
PROGRESS = (  # (stdout prefix, message to send)
    ("pass 1 (audio)", "Downloading audio..."),
    ("transcribing", "Transcribing..."),
    ("selecting clips", "Scoring moments..."),
    ("pass 2", "Cutting clips..."),
    ("captions:", "Writing captions..."),
)
HELP = ("Send me a YouTube link and I'll cut it into clips.\n"
        "/campaign NAME - set the caption campaign (no name: list them)\n"
        "/clips N - number of clips\n/status - is a job running\n/cancel - stop the running job\n\n"
        "Only clip videos you own or have permission to clip.")

state = {"campaign": None, "clips": None, "job": None}  # job: {"proc", "cancelled"} while running


def find_url(text):
    m = YT.search(text or "")
    return m.group(0) if m else None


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
        cur = state["campaign"] or "none"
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
    kill_tree(job["proc"])
    await update.message.reply_text("Cancelling...")


async def send_results(msg, started):
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        clips_dir = os.path.join(HERE, json.load(f)["clips_dir"])
    metas = [p for p in glob.glob(os.path.join(clips_dir, "*.json")) if os.path.getmtime(p) >= started]
    if not metas:
        await msg.reply_text("Finished, but no clips were produced.")
        return
    with open(max(metas, key=os.path.getmtime), encoding="utf-8") as f:
        files = [m["file"] for m in json.load(f)]
    caps = {}
    cap_path = os.path.join(clips_dir, "captions.txt")
    if os.path.exists(cap_path) and os.path.getmtime(cap_path) >= started:
        with open(cap_path, encoding="utf-8") as f:
            caps = parse_captions(f.read())
    sent = 0
    for n, path in enumerate(files, 1):
        path = path if os.path.isabs(path) else os.path.join(HERE, path)
        text = (caps.get(os.path.basename(path)) or "")[:1000]
        try:
            if os.path.getsize(path) > MAX_UPLOAD:
                await msg.reply_text(f"Clip {n} is over Telegram's 50 MB limit. File: {path}\n{text}"[:4000])
                continue
            with open(path, "rb") as v:
                await msg.reply_video(v, caption=text or None, supports_streaming=True)
            sent += 1
        except Exception as e:  # one bad upload must not lose the rest
            await msg.reply_text(f"Clip {n} could not be sent ({type(e).__name__}). File: {path}"[:4000])
    await msg.reply_text(f"Done: {sent} of {len(files)} clips sent.")


@guarded
async def on_text(update, context):
    msg = update.message
    url = find_url(msg.text)
    if not url:
        await msg.reply_text("Send a YouTube link (or /start for help).")
        return
    if state["job"]:
        await msg.reply_text("Busy with another job. /status or /cancel.")
        return
    cmd = [sys.executable, "-u", "clipper.py", url, "--vertical", "--best-available"]
    if state["clips"]:
        cmd += ["--clips", str(state["clips"])]
    if state["campaign"]:
        cmd += ["--campaign", state["campaign"]]
    started = time.time() - 1
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = await asyncio.create_subprocess_exec(*cmd, cwd=HERE, env=env, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.STDOUT)
    state["job"] = job = {"proc": proc, "cancelled": False}
    try:
        await msg.reply_text("Started. Downloading audio...")
        lines, last = [], "Downloading audio..."
        async for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            print(line)
            lines.append(line)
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
                await send_results(msg, started)
        else:
            await send_results(msg, started)
    except Exception as e:
        await msg.reply_text(f"Job error: {type(e).__name__}: {e}"[:500])
    finally:
        state["job"] = None


def main():
    from telegram.ext import Application, CommandHandler, MessageHandler, filters
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        sys.exit("error: TELEGRAM_BOT_TOKEN not set in .env")
    app = (Application.builder().token(token).concurrent_updates(True)  # so /cancel works mid-job
           .read_timeout(120).write_timeout(300).build())
    for name, fn in (("start", start), ("help", start), ("campaign", campaign_cmd), ("clips", clips_cmd),
                     ("status", status_cmd), ("cancel", cancel_cmd)):
        app.add_handler(CommandHandler(name, fn))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(MessageHandler(filters.ALL & ~filters.TEXT, start))  # non-text from strangers still gets the one reply
    print("bot running (Ctrl+C to stop)")
    app.run_polling()


if __name__ == "__main__":
    main()
