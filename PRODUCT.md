# clipforge

## What it is

A private tool that turns long videos into vertical Shorts on the user's own computer. It cuts a moment the user chooses (Manual) or asks Gemini to pick the best 20 to 60 second moments from the transcript (Auto), then renders 1080×1920 clips as filled-frame (or blurred-background) vertical clips with burned-in captions.

## Who uses it

One creator at a laptop, usually in the evening, turning a long video into several Shorts. They start a few jobs, then review: watch each clip, keep some, drop some, download the keepers.

## Product truth

- Runs on 127.0.0.1 only. No accounts, hosting, paid services, uploading or posting.
- Transcription is local (faster-whisper). Auto sends only the timestamped transcript text to Gemini; the API key never reaches the browser.
- One job runs at a time. Every job can be cancelled. Errors say what went wrong and how to fix it.
- Approved clips can be downloaded; nothing is deleted from disk by the web app.

## Brand commitments

- Plain words in the interface: job, clip, approve, reject, download. The film-editing world shows up in the visuals, not the vocabulary.
- No invented claims (speed, quality, user counts).
- The web app is branded Quimzo and follows the approved Lagoon design (warm off-white, white cards, ink text, one teal accent; Geist type; the sliced-Q logo in `clipforge/web/static/brand/`). See `DESIGN.md`. Python package, CLI and saved data stay named clipforge.
- The design is deliberately simple: features it does not draw (Open folder, log, frames, file name, remove) live in quiet secondary places, never deleted.
- The video is the hero of the review screen.

## Constraints

FastAPI + plain HTML/CSS/JS, no build step. Fonts and icons self-hosted so it works offline. Existing API routes keep working.
