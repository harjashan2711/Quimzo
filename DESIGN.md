---
name: Quimzo
description: Lagoon design. Calm, rounded and light: warm off-white, white cards, ink text and one teal accent. Source of truth is the three Lagoon files in "Claude outputs/".
colors:
  background: "#F6F7F5"
  card: "#FFFFFF"
  ink: "#0E1A1C"
  secondary: "#55636A"
  line: "#E2E6E4"
  lagoon: "#00857C"
  lagoon-hover: "#006B64"
  tint: "#DDF4F0"
  on-dark-accent: "#5FE6D4"
  error: "#B3261E"
  error-tint: "#FBE9E7"
fonts:
  sans: Geist 100-900 (everything)
  mono: Geist Mono 100-900 (times, file names, step numbers)
---

# Quimzo design: Lagoon

Source of truth: `Claude outputs/Main.dc.html` (landing), `Studio.dc.html` (studio) and `Logo.dc.html` (logo use).
Those files hold sample data and prototype logic; only the look, copy and motion are used. The product shows real data.
Fonts are self-hosted in `clipforge/web/static/fonts` (Geist and Geist Mono, SIL OFL, `OFL-Geist.txt`); no request leaves the computer.
Logo files are in `clipforge/web/static/brand/` (`quimzo-logo.svg`, `quimzo-logo-white.svg`, `quimzo-mark.svg`,
`quimzo-icon.svg`, `quimzo-icon-512.png`). The logo is the letter Q with a sliced ring: ink ring, Lagoon cut (`#5FE6D4` on dark).

## Screens
| Route | Screen |
|---|---|
| `/` | Landing: hero with link box (GET `/studio?source=&mode=auto`), The Cut scroll scene, timeline scene, three steps, dark review section with a small sample demo, closing call to action. The only place with sample illustrations, each labelled "Sample". |
| `/studio#/` | Home: "What are we cutting today?", one white card (source, Choose file, Start, mode switch, clip stepper or times), Gemini key notice, Recent projects |
| `/studio#/projects` | All projects grouped by day |
| `/studio#/job/<id>` | Working: real percent, thin progress track, steps (Done / Now / Next), activity, log, Cancel; also Failed / Cancelled / No clips with Edit and retry |
| `/studio#/job/<id>/clip/<n>` | Review: clips (left), video with real-waveform timeline (centre), details with Reject / Approve / Download (right) |

## Rules
- Lagoon marks primary actions, the current step, the chosen moment and approved states. No other accent. Errors use `#B3261E` on `#FBE9E7`.
- Pill buttons, 18-24px card radii, generous spacing. Soft shadow (`--lift`) only on the compose card, the video, toasts, dialogs and landing cards.
- Real data only in the studio: score, hook, reason, transcript and progress appear only when the job has them.
- Quiet secondary places for features the design does not draw: top bar (Open folder, ?, Setup status), folds in the details pane (Frames, Log), the File line with Open output folder and Remove project.
- Layout: Approve, Reject and Download stay visible at 1440x900 and 1024x768. On phones the review order is video, decisions, details, clip list.

## Motion
- No animation library, no build step. Animate transform, opacity and clip-path.
- Landing: CSS scroll-driven animations (`animation-timeline: view()` and named view timelines) for The Cut and the timeline scene, inside `@supports`. Without support, or with reduced motion, tall scroll tracks collapse and every scene shows its finished state.
- Studio: a short native view transition (cross-fade) when the screen changes; a plain fade where the browser lacks it; instant under reduced motion.
- Progress (percent, track, the print that fills in) follows the job's real percent only.
- `prefers-reduced-motion: reduce` turns off scroll scenes, transitions and moving effects.
