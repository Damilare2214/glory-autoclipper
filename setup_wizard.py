"""Friendly setup wizard.  Double-click setup.bat, or run:  python setup_wizard.py
Checks the tools, installs packages, helps you make a Telegram bot + free Groq key, writes .env, runs a final check.
Secret values are never printed."""
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.path.join(HERE, ".env")
UA = {"User-Agent": "glory-autoclipper-setup"}


def say(text=""):
    print(text)


def step(n, title):
    say(f"\n=== Step {n}: {title} ===")


def ask(prompt, secret=False):
    """Hidden input when possible; Enter alone returns ''."""
    try:
        return (getpass.getpass(prompt) if secret else input(prompt)).strip()
    except (EOFError, KeyboardInterrupt):
        sys.exit("\nSetup cancelled. Run setup.bat again any time; nothing is lost.")


def http(url, data=None, headers=None):
    req = urllib.request.Request(url, data=data, headers={**UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


# ---------- .env (merge, never drop existing values) ----------
def read_env():
    vals = {}
    if os.path.exists(ENV):
        with open(ENV, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
                if m and not line.lstrip().startswith("#"):
                    vals[m.group(1)] = m.group(2).strip("'\"")
    return vals


def write_env(updates):
    """Update/append KEY=value lines; every other line (comments, unknown keys) is kept as is."""
    lines = []
    if os.path.exists(ENV):
        with open(ENV, encoding="utf-8") as f:
            lines = f.read().splitlines()
    left = {k: v for k, v in updates.items() if v}
    for i, line in enumerate(lines):
        m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        if m and m.group(1) in left and not line.lstrip().startswith("#"):
            lines[i] = f"{m.group(1)}={left.pop(m.group(1))}"
    lines += [f"{k}={v}" for k, v in left.items()]
    with open(ENV, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_ids(raw):
    return [x.strip() for x in raw.replace(";", ",").split(",") if x.strip()]


# ---------- steps ----------
def check_tools():
    step(1, "Checking Python and ffmpeg")
    ok = {"Python 3.10+": sys.version_info >= (3, 10), "ffmpeg": shutil.which("ffmpeg") is not None}
    for k, v in ok.items():
        say(f"  [{'OK' if v else 'MISSING'}] {k}")
    if not ok["Python 3.10+"]:
        sys.exit("  Python is too old. Run in PowerShell:  winget install Python.Python.3.12\n"
                 "  Then close this window, open a new one, and double-click setup.bat again.")
    if not ok["ffmpeg"]:
        if shutil.which("winget") and ask("  ffmpeg is missing. Install it now with winget? (Y/n): ").lower() != "n":
            subprocess.run(["winget", "install", "-e", "--id", "Gyan.FFmpeg", "--accept-package-agreements",
                            "--accept-source-agreements"])
        sys.exit("\n  Now CLOSE this window, open a new one, and double-click setup.bat again\n"
                 "  (Windows only sees newly installed programs in a new window).\n"
                 "  If ffmpeg is still missing, install it by hand:  winget install Gyan.FFmpeg")


def install_packages():
    step(2, "Installing Python packages (a few minutes the first time)")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-r", os.path.join(HERE, "requirements.txt")])
    if r.returncode:
        sys.exit("\nPackage install failed. Check your internet connection and run setup.bat again.")


def telegram_token(env):
    step(3, "Your Telegram bot")
    if env.get("TELEGRAM_BOT_TOKEN"):
        say("  A bot token is already saved. Press Enter to keep it, or paste a new one.")
    else:
        say("  1. Open Telegram and search for @BotFather (the one with the blue tick).\n"
            "  2. Send  /newbot  and follow the questions (pick any name, and a username ending in 'bot').\n"
            "  3. BotFather replies with a token that looks like  123456789:ABCdef...  Copy it.")
    say("  (Pasting is invisible on purpose. Right-click to paste, then press Enter.)")
    while True:
        tok = ask("  Paste bot token: ", secret=True)
        if not tok and env.get("TELEGRAM_BOT_TOKEN"):
            return env["TELEGRAM_BOT_TOKEN"]
        if not re.fullmatch(r"\d{6,}:[\w-]{30,}", tok):
            say("  That does not look like a bot token (digits, a colon, then letters). Try again.")
            continue
        try:
            name = http(f"https://api.telegram.org/bot{tok}/getMe")["result"]["username"]
            say(f"  Token works. Your bot is @{name}")
            return tok
        except Exception:
            say("  Telegram rejected that token. Copy it again from BotFather.")


def groq_key(env):
    step(4, "Free Groq key (does the transcribing and clip picking)")
    if env.get("GROQ_API_KEY") and not env["GROQ_API_KEY"].lower().startswith("your"):
        say("  A Groq key is already saved. Press Enter to keep it, or paste a new one.")
    else:
        say("  1. Go to https://console.groq.com and sign up (free).\n"
            "  2. Open 'API Keys' > 'Create API Key', give it any name.\n"
            "  3. Copy the key (starts with gsk_). Use YOUR OWN key; do not share one between people.")
    while True:
        key = ask("  Paste Groq key: ", secret=True)
        if not key and env.get("GROQ_API_KEY"):
            return env["GROQ_API_KEY"]
        if not key.startswith("gsk_"):
            say("  Groq keys start with gsk_ . Try again.")
            continue
        try:
            http("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"})
            say("  Key works.")
            return key
        except urllib.error.HTTPError as e:
            say(f"  Groq answered {e.code}. " + ("The key is wrong; copy it again." if e.code in (401, 403) else "Try again in a minute."))
        except Exception:
            say("  Could not reach Groq. Check your internet and try again.")


def optional_keys(env):
    say("\n  Optional backups (press Enter to skip each; the tool works with Groq alone):")
    out = {}
    for var, hint in (("GEMINI_API_KEY", "free at https://aistudio.google.com/apikey"),
                      ("OPENROUTER_API_KEY", "free at https://openrouter.ai/keys")):
        out[var] = ask(f"  {var} ({hint}): ", secret=True) or env.get(var, "")
    return out


def find_telegram_ids(env, token):
    step(5, "Who may use the bot (Telegram ID)")
    ids = parse_ids(env.get("ALLOWED_USER_IDS", ""))
    say(f"  Saved IDs: {len(ids)}" if ids else "  No IDs saved yet.")
    say("  Only the IDs you list can use the bot. Let's look yours up.")
    while True:
        if ask("  Look up an ID now? Open your bot in Telegram, then type y and Enter (or just Enter to type IDs by hand): ").lower() == "y":
            got = wait_for_message(token)
            if got:
                say(f"  Found Telegram ID {got}.")
                ids.append(got)
            else:
                say("  No message arrived. In Telegram you can also message @userinfobot to see your ID.")
        raw = ask("  Type ID(s) to add, comma separated (or Enter to continue): ")
        for i in parse_ids(raw):
            if i.isdigit():
                ids.append(i)
            else:
                say(f"  '{i}' is not a number, skipped.")
        ids = list(dict.fromkeys(ids))
        say(f"  IDs saved so far: {', '.join(ids) or 'none'}")
        if ids and ask("  Add another person? (y/N): ").lower() != "y":
            return ",".join(ids)


def wait_for_message(token):
    """Poll getUpdates ~90 s; answer the sender with their ID (the real bot does the same)."""
    say("  Now send any message (e.g. 'hi') to your bot in Telegram. Waiting up to 90 seconds...")
    base = f"https://api.telegram.org/bot{token}"
    end, offset = time.time() + 90, None
    while time.time() < end:
        try:
            q = {"timeout": 5, **({"offset": offset} if offset else {})}
            for u in http(f"{base}/getUpdates?{urllib.parse.urlencode(q)}")["result"]:
                offset = u["update_id"] + 1
                m = u.get("message")
                if m and m.get("from"):
                    uid = m["from"]["id"]
                    http(f"{base}/sendMessage?{urllib.parse.urlencode({'chat_id': m['chat']['id'], 'text': f'Your Telegram ID is {uid}'})}")
                    return str(uid)
        except urllib.error.HTTPError as e:
            if e.code == 409:
                say("  The bot is already running somewhere (only one copy per token). Stop it and retry.")
                return None
        except Exception:
            time.sleep(2)
    return None


def final_check():
    step(6, "Final check")
    env = read_env()
    results = []

    def check(name, fn):
        try:
            detail = fn()
            results.append((name, True, detail or ""))
        except Exception as e:
            results.append((name, False, str(e).splitlines()[0][:100] if str(e) else type(e).__name__))

    def pkgs():
        import cv2, dotenv, faster_whisper, openai, telegram, yt_dlp  # noqa: F401
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError("OpenCV 5 installed; run: pip install \"opencv-python-headless<5\"")

    def need(var):
        if not env.get(var):
            raise RuntimeError(f"{var} missing in .env")

    def live(url, headers=None):
        http(url, headers=headers)

    def on_path(cmd):
        if not shutil.which(cmd):
            raise RuntimeError("not found; reopen the terminal after installing")

    check("ffmpeg on PATH", lambda: on_path("ffmpeg"))
    check("Python packages", pkgs)
    check(".env has bot token", lambda: need("TELEGRAM_BOT_TOKEN"))
    check("Telegram accepts the token", lambda: live(f"https://api.telegram.org/bot{env.get('TELEGRAM_BOT_TOKEN', '')}/getMe"))
    check(".env has Groq key", lambda: need("GROQ_API_KEY"))
    check("Groq accepts the key", lambda: live("https://api.groq.com/openai/v1/models", {"Authorization": f"Bearer {env.get('GROQ_API_KEY', '')}"}))
    check("At least one allowed Telegram ID", lambda: need("ALLOWED_USER_IDS"))
    for name, ok, why in results:
        say(f"  [{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"  -> {why}"))
    return all(ok for _, ok, _ in results)


def main():
    say("Welcome! This sets up the clipper step by step. You can stop (Ctrl+C) and run it again any time.")
    check_tools()
    install_packages()
    env = read_env()
    token = telegram_token(env)
    key = groq_key(env)
    extra = optional_keys(env)
    write_env({"TELEGRAM_BOT_TOKEN": token, "GROQ_API_KEY": key, **extra})
    ids = find_telegram_ids(read_env(), token)
    write_env({"ALLOWED_USER_IDS": ids})
    say("\nSettings saved to .env (keep that file private; it is never uploaded to GitHub).")
    if final_check():
        say("\nAll good! Double-click start_bot.bat, then send a YouTube link to your bot.")
    else:
        say("\nSome checks failed (see FAIL lines above). Fix them, then run setup.bat again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
