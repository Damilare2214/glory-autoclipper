If you are Claude Code reading this on a new machine, follow the setup steps in order, run the setup wizard, and tell the user clearly what is missing or what they need to do.

# GLORY AUTOCLIPPER

Turns a YouTube video into short, vertical (9:16) clips with caption suggestions. It downloads the audio, transcribes it (Groq Whisper), asks an LLM to score the best moments, downloads only those time ranges, crops them to follow the speaker's face, and can write TikTok captions for a campaign. You can drive it from the command line or from a Telegram bot.

**Only clip videos you own or have permission to clip, and follow each campaign's rules** (see `campaigns/*.json`).

## Quick start for non-technical users

1. Right-click the zip and choose **Extract All**. Open the extracted folder.
2. Double-click **setup.bat** and answer the questions. If Python or ffmpeg is missing it installs them for you; when it says so, **close the window and double-click setup.bat again** (Windows only sees new programs in a new window).
3. When setup shows all PASS, double-click **start_bot.bat** and leave the window open.
4. In Telegram, send a video link to your bot (YouTube, Twitch, or most other video sites).
5. Put your campaign's rules in a file in the `campaigns/` folder (copy `don-toliver-nitrous.json` as a template) and use `/campaign NAME` in the bot. The bundled campaign is only an example.

## Setup on Windows (details)

### 1. Prerequisites (setup.bat does this for you; manual commands if you prefer)

Open **PowerShell** and run each line:

```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
```

**Close the terminal and open a new one** after installing, otherwise Windows will not find the new programs (PATH only updates in new windows). Then check each install:

```powershell
python --version
ffmpeg -version
```

Each must print a version. If one says "not recognized", reopen the terminal once more, or install it again. Git is not needed for the zip.

### 2. Run the wizard

Double-click **setup.bat** (or run `python setup_wizard.py`). It:

- checks Python and ffmpeg (offers to install ffmpeg with winget) and says what is missing,
- installs the Python packages,
- walks you through creating your own Telegram bot (BotFather) and a free Groq key (console.groq.com); Gemini and OpenRouter keys are optional backups,
- finds your Telegram ID (message your bot and it replies with it) and lets you add more people,
- writes `.env` (existing values are kept; secrets are never printed),
- ends with a PASS/FAIL list.

Re-run it any time; it is safe to repeat.

### 3. Start the bot

Double-click **start_bot.bat**, then send a video link to your bot in Telegram. Commands: `/campaign NAME`, `/clips N`, `/status`, `/cancel`. Keep the window open while it works.

## Captions

Each clip gets one caption written on the video, near the top (not subtitles). The Telegram message carries only the hashtags, if the campaign has any.

## Which links work

YouTube, Twitch, and most sites that [yt-dlp supports](https://github.com/yt-dlp/yt-dlp/blob/master/supportedsites.md), plus direct video file links. These will not work: paid or DRM-protected services (Netflix and similar), streams that are still live, links to a whole playlist or channel, and videos without speech (clips are picked from what is said). Sites that require a login (Vimeo, often Instagram) need `download.cookies_from_browser` in `config.json`. A site can change and stop working; update with `python -m pip install -U "yt-dlp[curl-cffi]"`.

## Command line

```powershell
python clipper.py "https://www.youtube.com/watch?v=VIDEO_ID"
python clipper.py "URL" --vertical --clips 5 --campaign don-toliver-nitrous
python clipper.py "URL" --min 15 --max 40 --crop center
python clipper.py "URL" --recrop          # redo the crop from saved pieces, no re-download
python clipper.py "C:\videos\my_file.mp4" # a local file works too
```

Clips go to `clips/`; one suggested caption per clip (the best one) goes to `clips/captions.txt`.

**Need more clips from a video you already did?** Run it again (or send the same link to the bot again). Moments already turned into clips are skipped, so you get NEW clips each time. Use `--include-used` to allow the same moments again. Later clips score lower than the first batch, so expect weaker moments as a video gets used up.

## Settings in `config.json` that matter

| Setting | Meaning |
|---|---|
| `clip.min_sec` / `max_sec` | shortest / longest clip |
| `clip.top_n` | how many clips (`--clips N` overrides) |
| `clip.min_score` | score a moment needs to count as good |
| `clip.vertical`, `clip.crop_mode` | 9:16 crop; `subject` follows the face, `center` is plain |
| `transcribe.backend`, `groq_model`, `chunk_sec` | transcription (Groq by default) |
| `clip.tpm_limit`, `batch_size`, `request_token_budget` | keep requests under the provider's tokens-per-minute limit |
| `providers` | LLM list tried in order (Groq, Gemini, OpenRouter); a provider is skipped if its key is empty |
| `download.max_height`, `download.cookies_from_browser` | video quality; set to `"chrome"` only for age-restricted videos |

## Known limits

- Groq free tier: about **8000 tokens per minute**, so long videos take a few minutes (the tool paces itself).
- Groq accepts audio files up to **100 MB**; the tool splits audio into chunks to stay under it.
- Telegram bots can upload files up to **50 MB**; bigger clips are reported with their file path instead.
- **Only one running copy per bot token.** Two copies (or two laptops) with the same token fight each other. Each person should make their own bot.
- **Each person should use his own Groq key** so limits are not shared.

## Troubleshooting

| Problem | Fix |
|---|---|
| `CascadeClassifier` missing / `cv2` has no attribute | OpenCV 5 got installed. Run `pip install "opencv-python-headless<5"`. |
| ffmpeg error `-10054` / `4294957242` (connection reset) | Network hiccup. Re-run the same command; finished pieces are reused. |
| Groq `429` / rate limit | Wait a minute and re-run. Lower `clip.batch_size` if it keeps happening. Add a Gemini or OpenRouter key as backup. |
| Model name `404` / not found | The provider renamed or retired a model. Edit `model` for that entry in `config.json`'s `providers`. |
| `no JSON results found` | The model's answer was cut off or malformed. Re-run (it retries); if it persists, raise `max_tokens` for that provider or switch provider. |
| "Not authorized. Your Telegram ID is ..." | Add that number to `ALLOWED_USER_IDS` in `.env` (comma separated), restart the bot. |
| `python` / `ffmpeg` not recognized | Close and reopen the terminal after installing. |
| Bot says conflict / does not answer | Another copy is running with the same token. Close it. |

## Using GitHub instead (optional, for the owner)

To share through a private repo instead of a zip: install Git (`winget install Git.Git`), clone with `git clone <your-private-repo-URL>` (GitHub asks you to sign in), then run setup.bat as above.

### Add a collaborator to the private repo

On GitHub: open the repository, **Settings > Collaborators** (or **Collaborators and teams**), **Add people**, enter his GitHub username or email, and choose **Write** (or Read if he only needs to download). He accepts the invitation by email, then can clone. Never commit `.env`; it is git-ignored, and each person creates his own with the wizard.
