# clipforge

Cut a clip from a video URL or a local file and turn it into a **1080x1920 vertical video** that
fills the frame and follows the speaker. Shots where a vertical crop would lose important content
(groups, wide shots, slides, crowds) keep the whole picture on a blurred, zoomed copy of itself.

## Setup

clipforge needs a normal Windows Python (not MSYS2's) in a virtual environment, because
faster-whisper (used for `--captions`) installs from pip wheels built for it.

```powershell
winget install --id Gyan.FFmpeg -e      # FFmpeg + ffprobe (reopen the terminal afterwards)
py -3.14 -m venv .venv                  # from the project folder
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # yt-dlp, faster-whisper, OpenCV, FastAPI
.\.venv\Scripts\python.exe -m clipforge --check
```

(Or run `.\.venv\Scripts\Activate.ps1` once per terminal, then just use `python`.)

## Usage

```powershell
python -m clipforge SOURCE START END [-o OUTPUT_DIR]
```

- `SOURCE`: an `http(s)://` URL, or a path to a local video file (MP4 expected; most formats work)
- `START` / `END`: `90`, `90.5`, `1:30` or `0:01:30.25`
- Output goes to `./outputs/` as `<name>_<start>-<end>_vertical.mp4` (never overwrites).

Examples:

```powershell
python -m clipforge "https://www.youtube.com/watch?v=VIDEO_ID" 1:05 1:35
python -m clipforge "C:\Videos\talk.mp4" 0:30 1:00
```

### Framing (`--layout`)

- `auto` (default): the clip is split into shots at camera cuts, and each shot gets one of:
  - **fill**: crop to 9:16 and follow the speaker's face (YuNet face detector, OpenCV). Faces are linked
    into people across the shot, so foreground audience heads that flicker in and out are ignored and one
    missed detection can't flip the framing. A group that fits one crop is followed as a group. When people
    are too far apart for one crop, it follows whoever is clearly talking (a switch needs a clear lead and
    happens at most once a second), or the most prominent person; with no usable face it follows the main
    movement (with the camera's own panning removed).
  - **wide shot with a person**: when the face is small (under 10% of the frame height) the crop zooms in
    1.25x-1.6x on the person or group (the zoom is capped so the source is never enlarged more than 2.4x,
    so a 1080p source gets about 1.35x, a 4K one the full 1.6x). The head sits a little below the top
    edge and the face is kept away from the sides. Shots where no face was found at first get a second,
    sharper look at full resolution before they are called "no subject".
  - **blurred layout**: the whole picture on a blurred background, only for slides, crowds (5+ faces),
    several people who can't share a crop with nobody talking, or shots with no clear subject.
    A blurred shot under 1.5 s next to a filled one is filled too, so a quick cut never flashes the blur.

  The crop moves like a calm camera operator: it ignores small movements, bridges gaps (a head turned down)
  with a glide instead of a jump, eases into bigger moves with a speed limit, keeps the face at least 5% of
  the crop width (12% when it can) from either edge and never pans across a cut; layout changes happen exactly
  on the cut. The terminal prints what it chose, e.g.
  `Framing: fill-frame 86% (18 shots: 10 speaker, 3 person, 5 face); blurred layout 14% (2 shots: 2 crowd); 4 zoomed shots (1.27x-1.35x)`.
- `--prefer-fill` (the default; `--no-prefer-fill` turns it off) enables the wide-shot zoom, the second
  look at faceless shots and the short-shot rule above. Without it the stricter earlier rules apply: faces
  under 10% of the frame height always get the blurred layout.
- **Low-resolution sources:** if the plain 9:16 crop must be enlarged more than 2.2x (a source under about
  870 px tall, e.g. 960x720), clipforge prints a warning that the result will look soft, and wide shots
  that would need extra zoom keep the blurred layout instead.
- `fill`: always crop (shots with nothing to follow are centred). `blur`: always the blurred layout (the
  previous behaviour).
- Already-vertical sources are simply scaled to fill. If OpenCV or the face model is missing, or the
  analysis fails, the clip is rendered with the blurred layout and a note.
- The analysis adds time per clip (about 15-20 s for 35 s of 1080p on this machine when nothing else is
  running; more when several renders share the CPU).

### Web app: Quimzo (private, local)

```powershell
.\.venv\Scripts\python.exe -m clipforge web
```

Opens `http://127.0.0.1:8765` in your browser. The web app is called **Quimzo**; the Python package and
command are still `clipforge`. It only listens on this computer: no accounts, no hosting, nothing uploaded
anywhere. "Choose file" just copies the video into `outputs\.clipforge_web\uploads` for the job, and the
copy is deleted when the job ends.

- **`/`**: the landing page. "Open studio", or paste a link and press "Find my clips" to open the studio
  with that link filled in (nothing starts until you press Start).
- **`/studio`**: Home. Choose *Find clips for me* (1-10 clips via Gemini) or *I'll choose the times*
  (start, end, captions on/off), paste a link or file path, or use Choose file. Without a Gemini key, Find
  clips shows setup steps and starts nothing; it picks up a newly added `.env` without a restart. Recent
  projects are listed below; `Projects` shows them all.
- **Working**: the real percent, each step (Done / Now / Next), the current activity, the log and Cancel job.
  Failed and cancelled jobs show the reason with **Edit and retry** (refills the form) and Remove project.
- **Review**: clip list (ranked by Gemini's score when there is one), the clip large with a real-waveform
  timeline, and its title, hook, reason, transcript (the current line highlights; click to jump), frames and log.
  Reject (`X`) / Approve (`A`) / Download (`D`) stay in view. **Export N approved** downloads one clip or a .zip;
  Open folder (`O`); `?` lists every shortcut. Scores, hooks, reasons and transcripts show only when the job has them.
- Job history, approvals and cached thumbnails live in `outputs\.clipforge_web\`.
- Find-clips jobs save the transcript and word timings in `outputs\.clipforge_web\cache` (on this computer only), so a retry after a busy Gemini skips transcription. Delete those `transcript-*.json` files to forget them.
- Options: `--port 8766`, `--no-browser`, `-o OUTPUT_DIR`. Stop it with Ctrl+C.

**Design:** Quimzo, see `DESIGN.md` and `design-reference/`. Fonts are self-hosted in
`clipforge/web/static/fonts` under the SIL Open Font License (licences alongside): Geist and
Geist Mono. Earlier designs are backed up in `backups/` (`web-static-2026-11-05-proof-sheet`,
`web-static-2026-11-05-night-edit`).

**Landing page footage:** the sample videos in `clipforge/web/static/media/` are short, silent, re-encoded
cuts of Mixkit stock footage, so the captions shown over them are illustrative only. Sources:

- <https://mixkit.co/free-stock-video/portrait-of-a-man-speaking-on-a-podcast-44028/>
- <https://mixkit.co/free-stock-video/a-mature-beautiful-woman-talking-lively-to-the-microphone-in-52184/>
- <https://mixkit.co/free-stock-video/woman-recording-a-podcast-2951/>

Review the Mixkit terms before the landing page goes public. The original files are not in `static`.

### Captions

Add `--captions` to transcribe the clip locally and burn captions into the video:

```powershell
.\.venv\Scripts\python.exe -m clipforge "C:\Videos\talk.mp4" 0:30 1:00 --captions
```

- Runs entirely on your machine with faster-whisper's `small` model (downloaded once, ~480 MB,
  to `%USERPROFILE%\.cache\huggingface`). No account or paid service.
- Uses an NVIDIA GPU only if CUDA and its cuBLAS 12 / cuDNN 9 libraries actually load;
  otherwise the CPU (int8), which handles short clips fine.
- Captions show 1-4 words at a time (split at pauses and punctuation, at most two balanced lines) in
  large upper-case Archivo Black (148 px, 25% bigger than before) with a thick black outline and soft
  shadow. One-word captions are drawn 1.35x and two-word captions 1.18x that size (a two-word caption
  that would have to shrink on one line is stacked on two lines instead). The word being spoken turns
  Lagoon mint `#5FE6D4` on dark text (`--highlight cobalt` for blue) and gives a small pop of its own (100% -> 110% -> 100% in
  0.15 s); each new caption pops in (72% -> 108% -> 100% over 0.17 s).
- Text is measured from the font file and shrunk if needed, so it stays inside the Shorts/Reels safe
  area: x 100-940 (the right edge is kept clear of the like/comment/share column) and y 250-1440 (top bar
  and title/description area), including the outline and the pop. A one-line caption is centred on
  y=1290; taller ones move up to stay above y=1440.
- The spoken language is detected and double-checked (Whisper can mistake accented English for Welsh);
  force it with `--language en`.
- If the clip has no speech (or no audio), clipforge says so and renders without captions.
- Output is named `..._vertical_captions.mp4`.

### Automatic mode

Let Gemini pick the best moments and render each one as a captioned Short:

```powershell
.\.venv\Scripts\python.exe -m clipforge auto "https://www.youtube.com/watch?v=VIDEO_ID" --clips 3
```

1. Downloads the full video (or uses your local file).
2. Transcribes it locally with faster-whisper (progress bar).
3. Sends **only the timestamped transcript text** to the Gemini API (free tier) and asks for
   self-contained 20-60 s moments as JSON (start, end, title, hook, reason, score 1-100).
4. Checks every suggestion: valid times, snapped to spoken words, silent/music-only openings
   and tails trimmed, no long silent stretch inside, 20-60 s, no overlaps. Then ranks them by score.
5. Renders each clip as a 1080x1920 captioned Short into a new folder
   `outputs/<video>_auto_<date-time>/`, with `review.md` listing each clip's title, hook,
   timestamps, score and reason.

Nothing is uploaded or posted anywhere. On Gemini's free tier, Google may use the text you
send to improve its products, so don't use it on transcripts you need to keep private.

**API key:** get a free key at https://aistudio.google.com/apikey, then create a file named
`.env` in the project folder (see `.env.example`) containing `GEMINI_API_KEY=your-key`.
`.env` is in `.gitignore`. Alternatively set a `GEMINI_API_KEY` user environment variable.
The default model is `gemini-2.5-flash`. Change it with `--model` or a `GEMINI_MODEL`
variable; if the model doesn't exist, clipforge switches to the newest available Flash model.

#### Quality options (automatic mode)

All of these are on by default for `auto` (and so for Find clips in Quimzo). Each has an off switch:

| Option | What it does |
|---|---|
| `--no-pacing` | Pacing: pauses longer than 0.6 s inside a clip are shortened to about 0.15 s (only where the audio really is quiet), and clear `um`/`uh`/`erm` fillers are cut when the word timings leave a clean gap. "like" and "you know" are never cut. Captions are re-timed to the tightened clip and every join gets a short audio fade. The saved `start`/`end` stay the source times; the clip file can be a little shorter than `end - start`. |
| `--no-hook-title` | Hook title: Gemini returns a title of up to 6 words in the same selection request (no extra request); it is shown on a Lagoon (dark text on `#5FE6D4`) box at the top for the first 3 seconds with a gentle fade, inside the safe margins. |
| `--no-audio-fix` | Audio: light noise reduction (only when the recording is noisy), then two-pass loudness normalisation to about -14 LUFS with a true peak near -1.5 dB. Loudness before and after is printed in the job log and saved with the clip. |
| `--plain-captions` | Captions: by default one or two important words per caption (numbers, names, strong words) are coloured `#5FE6D4`. This turns that off (plain style). |

Also automatic, with no switch: a clean stacked split screen when two people are visible for most of a wide
shot, light sharpening and Lanczos scaling for sources below 1080p, and clip ranking that combines Gemini's score
with local signals (speech energy, pace, laughter/applause, face visibility, hook strength). The ranking weights
live in one place, `clipforge/ranking.py`, and each clip's signals are saved in `clips.json` (`signals`, `rank_score`).

**Captions:** style F (compact bold) is now the default for Find clips and manual cuts (`--caption-style F|E|A|classic`): small heavy uppercase Montserrat in one or two short lines of 2-5 words, a soft shadow, and one highlighted key word per caption alternating `#5FE6D4` and `#FFD54A`. E (editorial: small lowercase text with one big key word), A (clean, 55% size) and `classic` (the older large style) stay available. Captions of F and E use **one fixed position for the whole clip**, never moved per caption or per shot: the lower third by default; if that spot would cover the mouth for more than 40% of the clip (checked on the face scan of the whole clip), one alternative is chosen for the entire clip (slightly lower first, then the upper third) and the reason is logged. Fonts: Inter and Montserrat (SIL OFL, licences in `clipforge/fonts`). Comparison clips: `quality/caption-styles/`.

**Polish options (automatic mode, all with an off switch):**

| Option | Default | What it does |
|---|---|---|
| `--pacing off\|light\|tight` (`--no-pacing` = off) | tight | tight: pauses over 0.45 s cut to about 0.12 s, breaths between sentences, um/uh/erm and false starts like "I, I think" removed; light: pauses over 0.6 s to 0.15 s and fillers only. Every cut point is checked: a longer audio fade where the level jumps (clicks), and a tiny 7% punch-in where the face would visibly jump. |
| `--no-hook-title` | on | A hook title (up to 6 words, from the selection answer or the clip title) on every clip for 3 seconds: small heavy uppercase, one word in `#FFD54A`, on a rounded dark backing (85% opaque), 8.5% from the top, fixed position, quick fade. Never skipped because of a face. |
| `--cold-open` | off | Plays the strongest 2-4 second line from inside the clip first (asked for in the same selection request; skipped when missing or invalid), then the normal start. Captions and audio stay in sync. |
| `--motion off\|subtle\|lively` | subtle | Dynamic zoom on cropped shots: a slow push-in (3-4%) on shots over 4 s and eased punch-ins on key words (at most 5% subtle / 8% lively, about 0.6 s in and 0.8 s out, at most one every 6 s). Faces always stay fully inside; a close-up whose face already fills the frame is not zoomed; the caption position stays fixed. |
| `--punch-style smooth\|cut` | smooth | cut: an instant clean cut to 108% on a key word, held until the end of that sentence, then an instant cut back. |
| `--render-engine opencv\|ffmpeg` | opencv | opencv draws every frame with exact (float) crop positions and sizes, so slow zooms and tracking no longer step in whole pixels; ffmpeg is the older whole-pixel crop filter (also the automatic fallback if the new engine fails). The new engine takes about 1.25x as long per clip overall (about 1.6x for the render step itself); `--render-fps 30` makes it about twice as fast, and the environment variable `CLIPFORGE_INTERP=linear` is faster still (a little softer). |
| `--no-voice-eq` | on | A gentle voice EQ and light compression before the loudness step (-14 LUFS, true peak under -1.5 dB). Noise reduction runs only when background noise is clearly present. |

Style F captions are never moved to the upper third: one fixed position per clip, the lower third by default, slightly lower (inside the safe margin) when the default would cover the mouth for more than 40% of the clip. Clip ranking also uses how well the first sentence works alone, whether the clip ends on a payoff, and whether the speaker is on screen. `quality.polish_compare` renders four versions of the same moments side by side (`quality/UPGRADE_REPORT.md`).

`quality/` holds the benchmark (`python -m quality.run_benchmark`), the before/after tool and
`quality/UPGRADE_REPORT.md`; see `quality/README.md`.

For URLs, clipforge asks yt-dlp to download only the requested range. If a site doesn't
support that, it downloads the full video and trims locally. Videos that need a login,
payment or other special access are refused with an explanation; clipforge never tries to
get around those restrictions.

## Files

| File | Purpose |
|---|---|
| `clipforge/__main__.py` | Makes `python -m clipforge` work |
| `clipforge/cli.py` | Arguments, the progress steps, input checks, error printing |
| `clipforge/checks.py` | Finds ffmpeg / ffprobe / yt-dlp and prints install instructions |
| `clipforge/timecodes.py` | Parses and formats times |
| `clipforge/downloader.py` | Runs yt-dlp (range download, falling back to a full download), detects access restrictions |
| `clipforge/renderer.py` | ffprobe check + the FFmpeg render: fill-frame crop (moved frame by frame) and/or blurred layout per shot, captions burned in, progress bar |
| `clipforge/framing.py` | Shot cuts, face/speaker/motion analysis and the smoothed crop path for fill-frame framing |
| `clipforge/models/` | YuNet face detection model (OpenCV Zoo, MIT licence alongside) |
| `clipforge/fonts/` | Archivo Black caption font (SIL Open Font License alongside) |
| `clipforge/autoclip.py` | `auto` mode: API key loading, Gemini request, validation/ranking, rendering, `review.md` |
| `clipforge/web/server.py` | FastAPI app (127.0.0.1 only), API routes, `python -m clipforge web` |
| `clipforge/web/jobs.py` | Background job queue: runs the clipforge CLI, parses progress, stores approvals |
| `clipforge/web/static/` | `landing.html` (`/`), the studio `index.html` + `app.css` + `app.js` (`/studio`, no build step), `fonts/` |
| `clipforge/media.py` | Contact sheets and poster frames (FFmpeg) |
| `DESIGN.md`, `PRODUCT.md` | The design system and the product brief |
| `clipforge/captions.py` | `--captions`: audio extraction, faster-whisper transcription, word grouping, safe-area caption layout, `.ass` caption file |
| `clipforge/textmetrics.py` | Reads text widths from the caption font file (no Pillow needed) so captions can be fitted to the safe area |
| `clipforge/__init__.py` | Version and the friendly error type |
