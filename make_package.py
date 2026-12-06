"""Build ../GLORY-AUTOCLIPPER-share.zip for a partner (no git needed).  python make_package.py
Whitelist only; scans every file for keys/tokens and for your own secrets from .env before zipping."""
import glob
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(os.path.dirname(HERE), "GLORY-AUTOCLIPPER-share.zip")
ROOT_FILES = ["config.json", "requirements.txt", "README.md", ".env.example", "setup_wizard.py", "setup_check.py",
              "setup.bat", "start_bot.bat"]
PATTERNS = {  # name -> regex
    "Groq key": r"gsk_[A-Za-z0-9]{10,}", "Google key": r"AIza[0-9A-Za-z_-]{20,}",
    "sk- key": r"\bsk-[A-Za-z0-9_-]{16,}", "Telegram token": r"\b\d{8,10}:[A-Za-z0-9_-]{30,}",
}


def files():
    py = [f for f in glob.glob(os.path.join(HERE, "*.py")) if os.path.basename(f) != "make_package.py"]
    camp = glob.glob(os.path.join(HERE, "campaigns", "*.json"))
    extra = [os.path.join(HERE, f) for f in ROOT_FILES if os.path.exists(os.path.join(HERE, f))]
    return sorted({os.path.relpath(p, HERE).replace("\\", "/") for p in py + camp + extra})


def own_secrets():
    """Values from your local .env (token, keys, Telegram IDs): they must never appear in the zip."""
    out, env = set(), os.path.join(HERE, ".env")
    if os.path.exists(env):
        for line in open(env, encoding="utf-8"):
            if "=" in line and not line.lstrip().startswith("#"):
                for v in re.split(r"[,;]", line.split("=", 1)[1].strip().strip("'\"")):
                    if len(v.strip()) >= 6:
                        out.add(v.strip())
    return out


def scan(names):
    secrets, hits = own_secrets(), []
    for n in names:
        text = open(os.path.join(HERE, n), encoding="utf-8", errors="replace").read()
        hits += [f"{n}: looks like a {k}" for k, rx in PATTERNS.items() if re.search(rx, text)]
        hits += [f"{n}: contains a value from your .env" for v in secrets if v in text]
        if re.search(r"C:\\Users\\", text):
            hits.append(f"{n}: contains a personal Windows path")
    return hits


def main():
    names = files()
    hits = scan(names)
    if hits:
        sys.exit("STOPPED, nothing zipped. Found:\n  " + "\n  ".join(hits))
    if os.path.exists(ZIP):
        os.remove(ZIP)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(os.path.join(HERE, n), f"GLORY-AUTOCLIPPER/{n}")
    print(f"scan clean. {len(names)} files in {ZIP}")
    for n in names:
        print("  ", n)
    print(f"size: {os.path.getsize(ZIP) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
