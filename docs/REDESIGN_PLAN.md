# clipforge web app: complete redesign plan

Written 2026-11-05. Status: **built** the same day with the recommended answers to section 9: direction A "Proof Sheet", the three-part workspace, plain wording. The result is described in `DESIGN.md`.

The current page borrows krazelo's look (forest and lime, Bricolage, the Source Strip). This plan replaces it with a visual world taken from clipforge's own job, and replaces the long scrolling feed with a review workspace.

Inputs used: `skills/impeccable` (new-work, shape, operate, craft-floor), `skills/emil-design-eng`, `skills/web-design-guidelines` (as the final review), and references from `awesome-design-md-main/design-md` (Runway, DJI, Apple, The Verge, Raycast, Wired, Spotify, Figma, Framer, PlayStation, Nike, ElevenLabs).

> Note on process: impeccable's `context` and `concept-seed` scripts download and run a helper binary. I did not run them. The direction work below follows new-work.md by hand, so the direction contract will record `seed: none (unavailable)`.

---

## 1. What stays true (product truth)

Nothing about what clipforge does changes. Only the look and the layout do.

- **Two jobs:** Manual cut (link or file, start, end, captions on/off) and Auto clips (link or file, 1 to 10 clips, Gemini picks 20 to 60 s moments).
- **Review:** preview, approve or reject, download approved (one file or a .zip), open the output folder.
- **Live jobs:** one at a time in the background, step-by-step progress, cancel, clear errors, the raw log on demand.
- **Privacy and setup:** runs on 127.0.0.1 only, nothing uploaded, the Gemini key never reaches the page, missing-key setup steps shown before anything downloads.
- **Constraints:** FastAPI plus plain HTML, CSS and JS (no build step), fonts self-hosted so it works offline, every existing API route keeps working.

## 2. Who uses it, and where

One creator, at a laptop, usually in the evening in a dim room, turning a long video into Shorts. They run a few jobs, then sit and **review**: watch each clip, keep some, drop some, download the keepers.

**Mode:** Operate (impeccable). The page is a working tool. The visual world may supply type, palette, density and one signature move; navigation and controls stay standard.

**Light or dark, from the scene:** video should be judged on a neutral grey surround (what colour-grading suites use), not pure black and not white. The decisions themselves are marked on one lit surface. So the shell is a dark **neutral grey**, and the place where you mark picks is a **paper-white sheet**.

## 3. What is wrong with the current page

1. **It's krazelo's identity**, not clipforge's.
2. **Feed layout:** jobs stack in one long scroll. With 10 jobs and 30 clips, review means scrolling, and the composer takes the whole first screen even when you only want to review.
3. **No overview:** clips show as full-size players; there's no way to see all candidates at a glance and compare.
4. **Review is mouse-only:** no keyboard flow for "next clip, keep, next, drop".
5. **No sense of where the clip came from** for manual jobs, and Auto jobs only show a speech-density bar.

## 4. Directions

Following new-work.md: the category default for video tools is "near-black with one neon accent" (which is what we have now) and its predictable opposite is "cream paper with a serif". Both are ruled out. Candidates came from the creator's world before the web, spanning three families: photographic proofing (contact sheet, lightbox), production paperwork (slate, camera report, film-can label), and broadcast graphics (open captions, colour bars).

### Direction A, recommended: "Proof Sheet"

**Thesis:** choosing the best moments from footage is what a photographer's **contact sheet** was for. You lay out every frame, circle the keepers with a red grease pencil, and strike the rejects. clipforge's review becomes exactly that: the source video laid out as a real contact sheet, Gemini's picks circled on it, and your Approve and Reject drawn as grease-pencil marks.

**Why it fits:** the mechanism (pick a few moments out of a long strip) *is* the artifact, so the metaphor carries real information instead of decoration. It also gives the page a genuine light surface without falling into the cream-paper look: proof paper is a cool, neutral white, and it sits on a grey table.

#### References, mixed

Each reference lends a **discipline**, never its clothes (its fonts, colours or logo shapes).

| Reference | What we take | What we leave |
|---|---|---|
| **Runway** | Footage *is* the interface: frames and video carry the colour, the chrome stays invisible. No shadows. One type family for everything. | Its black canvas and full-bleed marketing photography. |
| **DJI** | Showroom tiles with even gutters for the frame grid; a **sticky action bar** (their purchase bar) for "3 picked · Download". Small coloured rank labels become our amber clip numbers. | Its blue pills and white store layout. |
| **Apple** | One action colour; chrome recedes so the product image leads; shadow only under the one floating object. | SF Pro and the alternating light/dark marketing chapters. |
| **The Verge** | StoryStream: a vertical timeline with timestamps on a rule becomes the **jobs list**, each job a stop on the line with its time. | Its acid mint and ultraviolet colour blocks and big rounded radii. |
| **Raycast** | Keyboard-first density; shortcut hints shown beside actions; hairline 1px borders on a dark surface ladder. | Its pure-black canvas and white CTA pill. |
| **Wired** | Strict ink-on-paper typography inside the sheet: black text, generous margins, no tinted boxes. | Its tall display serif. |
| **Spotify** | The loupe is "content-first darkness": the video glows, the controls are a round play button and a quiet scrubber. | Its green and pill-shaped everything. |

#### Palette (contrast measured, WCAG)

| Token | Hex | Used for | Contrast |
|---|---|---|---|
| `table` | `#2b2b29` | Shell ground: top bar, jobs rail, loupe | |
| `table-raised` | `#353532` | Hover rows, inputs on the table | |
| `table-line` | `#464642` | Hairlines on the table | |
| `on-table` | `#ecebe6` | Text on the table | 11.9:1 |
| `on-table-muted` | `#a8a8a2` | Secondary text on the table | 5.9:1 (5.2:1 on raised) |
| `paper` | `#f3f3f0` | The proof sheet (centre work area) | |
| `paper-line` | `#d9d9d4` | Hairlines on paper | |
| `ink` | `#161615` | Text on paper | 16.3:1 |
| `ink-muted` | `#5e5e59` | Secondary text on paper | 5.9:1 |
| `rebate` | `#0e0e0d` | The black film border that frames hold in | |
| `edge` | `#f2a51a` | Edge-print numbers on the rebate (timecodes, clip numbers). **Numbers only.** | 9.4:1 on rebate |
| `grease` | `#c8261c` | The editor's hand: pick circles, the primary button, the "picked" count | 5.0:1 on paper; white on it 5.6:1 |
| `grease-on-table` | `#ff5a4a` | The same red where it sits on the dark table | 4.6:1 |

**Colour rules**

- **Red is the editor's hand.** It marks picks and commits actions (the primary button). It is never decoration.
- **Errors are not red,** so they can't be confused with "picked". A failed job shows a plain sentence in ink, an alert icon, and a black rebate tag with amber "NG" (film shorthand for "no good"). The sentence carries the meaning; the tag is the accent.
- **Amber appears only as edge-print numbers on black.** Video thumbnails supply all other colour.

#### Type

- **Archivo** (variable: width 62–125, weight 100–900; OFL; self-hosted). One family does every job through its width axis, the Runway discipline:
  - Expanded (wdth 118, wght 760): page and job titles.
  - Normal (wdth 100): interface text and generated content.
  - Condensed (wdth 75, wght 600): small labels and buttons.
- **Martian Mono** (OFL): edge-print timecodes, scores, percentages, counts. Numbers only, set in amber on rebate or ink on paper.
- Neither font appears in impeccable's overused-defaults list, and neither was used in krazelo.

#### Shape, depth, iconography

- Frames are square-cornered (film has no rounded frames). Controls have a 3px radius; the round play button is the one circle.
- No shadows except the floating action bar and the shortcut sheet (Apple: shadow only under the floating object). Depth comes from the table/paper contrast and hairlines.
- Icons: Lucide outline at 1.75px stroke. The grease-pencil marks are drawn SVG strokes, not icons.

#### Signature move

**The contact sheet with grease-pencil marks.**

- **Contact sheet:** each job opens on a real contact sheet of the source: 24 frames grabbed evenly from the whole video, laid in film-strip rows on black rebate, each frame edge-printed in amber with its timecode (`04:12`). Gemini's moments appear as **red grease-pencil circles** around the frames they span, numbered in the margin. Manual cuts get a strip of 8 frames from the clip itself.
- **Clip frames:** below the sheet, each clip is a frame (its poster image) in the grid.
  - **Approve** draws a red circle around it in one 260 ms stroke.
  - **Reject** strikes it with two graphite strokes and desaturates it.
  - **Undo** erases the mark.
- **Hand-drawn feel:** the circles are slightly irregular and seeded per clip, so each mark looks drawn but stays the same on every reload.
- Everything else on the page is quiet so this is the one thing you remember.

### Direction B, alternate: "Slate"

- **Look:** the production clapperboard and camera report. A black slate ground, chalk-white text, and fields in condensed caps on each job (SOURCE · TAKES · DATE). Status uses the SMPTE colour bars: setup status is literally a row of colour bars, one per tool, and running jobs fill a bar segment by segment.
- **Type:** Familjen Grotesk (UI), Anybody condensed (slate fields), JetBrains Mono (numbers).
- **Honest risk:** on a working tool the slate drifts into costume (impeccable warns about this on Operate surfaces). Colour bars are loud, and the darkest bar (blue) fails as text (2.8:1), so it could be used only as a fill. It's also close to the dark-studio default we're leaving.

### Direction C, alternate: "Lightbox"

- **Look:** a photo editor's lightbox. A glowing white surface (`#fbfbfa`), clips as slide mounts with numbers written in the mount margin, and **coloured dot stickers** for decisions (green = keep, red = drop, yellow = maybe), which is real editorial practice. Hovering shows a loupe magnification.
- **Type:** Schibsted Grotesk and JetBrains Mono.
- **Honest risk:** a bright white surround is wrong for judging video colour and harsh in the evening scene described above. The dots are also smaller and less legible than A's marks.

### Standing option: "Studio dark" (the category standard)

A near-black workspace like Raycast or Linear, one accent colour, standard cards. Familiar and safe. Listed so you can choose it, not recommended.

---

## 5. New layout: a review workspace (applies to A, B or C)

The long feed becomes a three-part workspace, like a photo editor's library: **list → sheet → loupe.**

```
┌───────────────────────────────────────────────────────────────────────────────────────────┐
│ clipforge     ● FFmpeg ● yt-dlp ● Captions ● Gemini key        outputs\   [+ New job]  ?   │  top bar (table)
├──────────────────┬───────────────────────────────────────────────┬────────────────────────┤
│ JOBS             │  Beat Professional Athlete Win 100 000        │  ┌──────────────────┐  │
│ ─●─ 4:24 PM      │  Auto · 3 of 3 found · 10:24 · youtu.be/…     │  │                  │  │
│  │ Beat Pro…     │  ┌───────────────────────────────────────────┐│  │   9:16 preview   │  │
│  │ 2 of 3 picked │  │▮▮▮▮▮▮▮▮  contact sheet: 24 frames  ▮▮▮▮▮▮▮││  │  (loupe, video   │  │
│ ─○─ 4:10 PM      │  │▮▮(①)▮▮▮▮ red circles = Gemini picks ▮(②)▮▮││  │   on grey)       │  │
│  │ Podcast 42    │  │▮▮▮▮▮▮(③)▮ amber edge timecodes ▮▮▮▮▮▮▮▮▮││  │                  │  │
│  │ Transcribe 57%│  └───────────────────────────────────────────┘│  └──────────────────┘  │
│ ─●─ 3:51 PM      │                                               │  ▶ ▁▃▅▇▅▃▂▁▃▅▇▅  0:04   │
│  │ my clip       │  CLIPS                                        │  ① 1:12–1:41 · 29s  91 │
│  │ 1 clip · done │  ┌─────┐  ┌─────┐  ┌─────┐                    │  He bet his season…    │
│ ─✕─ 3:48 PM      │  │ ①   │  │ ②   │  │ ③   │  frames, poster    │  “If I miss this…”     │
│  │ NG · failed   │  │(◯)  │  │     │  │ ╳   │  images, marks     │  Why: clear stakes…    │
│                  │  └─────┘  └─────┘  └─────┘                    │  [Approve A] [Reject X]│
│                  │ ┌──────────────────────────────────────────┐  │  [Download D]          │
│                  │ │ 1 picked · 1 rejected · 1 to review   [Download picked] [Open folder]│ ← sticky bar
└──────────────────┴───────────────────────────────────────────────┴────────────────────────┘
```

| Region | Width (≥1280) | Holds |
|---|---|---|
| Top bar | full | wordmark, setup status, output folder, **New job**, shortcut sheet (`?`) |
| Jobs rail | 280 px | timeline of jobs (The Verge's StoryStream): time on the rule, title, mode glyph, live step and %, picks count, NG for failures |
| Sheet | fluid | selected job: header, contact sheet, clip frames grid, sticky action bar |
| Loupe | 380 px | selected clip: player, waveform scrubber, timecodes, title, hook, reason, score, adjustments, Approve / Reject / Download with key hints |

**New job** opens the composer in the sheet area (not a modal): source field, Manual/Auto switch, times or clip count, captions, and the red **Start** button. On first run with no jobs, the composer *is* the sheet, with a short "how it works" strip beneath it.

### Responsive

- **1280 px and wider:** three columns as drawn.
- **900–1279 px:** the jobs rail collapses to a "Job ▾" switcher in the sheet header; sheet and loupe stay side by side.
- **Under 900 px:** one column. Jobs list → tap → sheet → tap a frame → the loupe opens full screen with Back. The sticky bar stays at the bottom. The keyboard map still works with a hardware keyboard.

### Keyboard (Raycast discipline: every review action has a key, shown beside its button)

| Key | Action |
|---|---|
| `←` `→` or `J` `K` | previous / next clip |
| `Space` | play / pause |
| `A` | approve (again to undo) |
| `X` | reject (again to undo) |
| `D` | download (approved only) |
| `[` `]` | previous / next job |
| `N` | new job |
| `O` | open output folder |
| `?` | shortcut sheet |
| Waveform scrubber | `←` `→` 1 s, `Shift` 5 s, `Home` / `End` |

Shortcuts never fire while typing in a field, and none needs a modifier key.

### States designed explicitly

First run (no jobs) · composer validation (bad time, end before start, no source) · missing Gemini key (Auto only, before any download) · queued · running (each step, cancel) · finished · failed (NG with plain reason and fix) · cancelled · no speech found (captions skipped, said plainly) · clip file moved or deleted · old jobs without thumbnails (generated on demand) · very long titles · 10 clips in one job · 50+ jobs in the rail.

## 6. Motion (emil-design-eng)

- **Easing:** `cubic-bezier(0.23, 1, 0.32, 1)` for UI. Durations: 160 ms press, 200–250 ms panels, 260 ms grease-pencil stroke. Only transform, opacity and SVG stroke-dashoffset are animated.
- **The one authored moment** is the grease-pencil mark drawing on. Nothing else gets a showpiece animation.
- **Not animated:** keyboard actions (A, X, arrows) apply their mark instantly; only mouse clicks draw the stroke. Selecting a clip swaps the loupe without a transition.
- **Hover only on real pointers.** With reduced motion, marks appear fully drawn and nothing moves.

## 7. Backend work this needs

All additive; existing routes are unchanged.

1. **Contact sheet of the source (Auto):** while the source video still exists (before the temporary folder is deleted), grab 24 evenly spaced frames into `contact.jpg` (an 8×3 tile, about 160 px per frame) in the clip folder. One FFmpeg call, a few seconds.
2. **Strip for manual cuts:** 8 frames from the rendered clip, generated on first view and cached.
3. **Poster per clip:** a 360×640 JPEG from the clip's midpoint, cached beside it, and served at `GET /api/jobs/{id}/clips/{n}/poster`.
4. **Thumbnails endpoint:** `GET /api/jobs/{id}/contact` (image plus the timecode of each tile).
5. **Remove a job from the list** (keeps files): `DELETE /api/jobs/{id}`, only for jobs that aren't running.
6. Keep everything else: waveform peaks, Range video, approvals saved in `jobs.json`, security checks.

## 8. Build phases (after you choose)

Each phase ends with something visible and checked.

0. **Brief:** write `PRODUCT.md` (product truth from sections 1–2) and the direction contract in `.impeccable/surfaces/web.md`. No code.
1. **Foundations:** tokens, self-hosted fonts with licences, icon sprite, base elements (buttons, inputs, kbd hints, focus ring, selection, scrollbars). Check: a token sheet page plus a contrast table.
2. **Shell:** top bar, jobs rail, sheet, loupe; hash routing (`#/job/<id>/clip/<n>`) so reload keeps your place; responsive collapse. Check: screenshots at 1440, 1280, 1024 and 390, with no sideways scroll.
3. **Composer:** both modes, validation, file copy progress, key notice. Check: the existing API tests pass, plus a UI run of each mode.
4. **Jobs rail and live progress:** timeline rows, steps, cancel, failure (NG). Check: a real YouTube job end to end in the browser.
5. **Backend thumbnails** (section 7). Check: new API tests; old jobs backfill on demand.
6. **Sheet:** contact sheet, Gemini circles, frames grid, sticky action bar. Check: a demo Auto job injected in the test browser only (until the key exists).
7. **Loupe and review:** player, waveform scrubber, details, Approve/Reject marks with the drawn stroke, keyboard map. Check: a Playwright keyboard-only review of a whole job.
8. **States and polish:** every state in section 5, reduced motion, overlong content.
9. **Review and record:**
   - impeccable `critique` and `audit`, emil-design-eng's before/after table, and the web-design-guidelines checklist.
   - A fresh finish-review pass, then `DESIGN.md` written from the built result.
   - README updated, and the old krazelo-derived CSS removed.

**Done means:** all API tests pass, keyboard-only review works, no console errors, the screenshots are reviewed, and `DESIGN.md` describes what was built.

## 9. Decisions needed from you

1. **Direction:** A "Proof Sheet" (recommended), B "Slate", C "Lightbox", or the standard "Studio dark".
2. **Layout:** the three-part workspace (list → sheet → loupe), or keep a single scrolling page with the new look?
3. **Wording:** plain words everywhere ("job", "clip", "approve"), with the film world only in the visuals (recommended), or lean into film terms ("roll", "take", "pick")?

## 10. Out of scope

AI changes, uploading or posting, accounts, hosting, paid services, GPU setup, and changes to the CLI's behaviour.
