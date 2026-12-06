# Demo video: the full cut

- **Status:** full-resolution cut rendered, with music and with music plus sound effects, for the owner to watch. Nobody has watched or listened to it; everything below is measured from the files or inspected in still frames.
- **Source of truth:** `docs/demo/script.md` (shot list, captions, numbers) and the approved stills in `docs/demo/stills/`. Look and gates: the `film-style` skill.
- **Code:** `asset/glassbox-video/` (Remotion 4.0.548). The cut is `src/film/`; it reuses the stills' layouts from `src/Stills.tsx` (the stills re-render byte-identical after the refactor).

## Outputs (gitignored, in this worktree)

| File | Audio | Duration (ffprobe) | Video | Audio stream | Size | Integrated loudness | True peak |
|-|-|-|-|-|-|-|-|
| `docs/demo/out/glassbox-demo.mp4` | music + effects | 173.077 s (2:53.08) | 1920x1080, H.264, 30 fps, yuvj420p | AAC 48 kHz stereo | 61,849,606 B (59.0 MiB) | -14.4 LUFS | -1.6 dBTP |
| `docs/demo/out/glassbox-demo-nosfx.mp4` | music only | 173.077 s (2:53.08) | same | same | 61,849,606 B | -14.4 LUFS | -2.5 dBTP |
| `docs/demo/out/glassbox-demo-draft-960.mp4` | music + effects | 173.077 s | 960x540 draft | same | 26,695,031 B | -14.4 LUFS | -1.6 dBTP |

Loudness and true peak: `ffmpeg -i <file> -af ebur128=peak=true -f null -` (summary block). Both full renders stay under -1 dBTP by gain alone (music gain 0.75, -2.5 dB; no limiter).

- `docs/demo/out/frame-sheet.png`: one frame every 5 s of the master (35 frames, 3224x2556). Committed copy, downscaled: `docs/demo/video-frame-sheet.png` (1600 px wide, 579 KB).
- `docs/demo/out/draft-sheets/sheet-0.png` to `sheet-5.png`: the 2 fps contact sheets of the draft, 30 s per sheet, one row per 3 s.

## Music and beat grid

- **Track:** "Can't Stop My Feet !" by Loyalty Freak Music, CC0 1.0 (details, SHA-256 and source in the main checkout's `docs/demo/audio/MUSIC.md`). The copy at `docs/demo/audio/music.mp3` matches SHA-256 `5cedc66e…652ba`; Remotion reads it from `asset/glassbox-video/public/audio/music.mp3` (gitignored copy).
- **Beat detection:** the `saas-product-demo-video` skill's `scripts/detect-beats.py` (librosa beat tracker, lag to the hits measured and removed), run in a project-local venv:
  `uv venv asset/glassbox-video/.venv && uv pip install --python asset/glassbox-video/.venv/bin/python -r asset/glassbox-video/tools/audio/requirements.txt`, then
  `asset/glassbox-video/.venv/bin/python ~/.claude/skills/saas-product-demo-video/scripts/detect-beats.py docs/demo/audio/music.mp3 --fps 30 --out asset/glassbox-video/src/film/beats.json`.
  The script is not copied into the repo; its output `src/film/beats.json` is committed.
- **Measured:** 130.0 BPM (second opinion 129.2), 400 beats, first beat at frame 0, an even grid (tracked beats within 30 ms of it), tracker lag 34 ms removed, grid reliability "good", backbeats are the odd beat indices with confidence 0.92. Biggest lift in the music: beat 102 (47.07 s).
- **Timing:** every event is a beat index in one table, `src/film/timing.ts` (`CUT`, `AT`, `MOVE`, `SFX`); `frameOf(beat)` looks each beat up in `beats.json`, never computed from a tempo. Every cut sits on a backbeat (odd index) except the first frame. Captions and arrivals start on beats; a few arrivals at a cut start 4 frames early so the cut frame is never an empty stage.
- **Fade:** the music plays from 0:00 and fades linearly to silence over the last 5 s, reaching zero on the last frame (168.08 s to 173.07 s).
- The 151 BPM placeholder grid of the first draft is gone; nothing in the source refers to it.

## Sound effects

Synthesized in code by `asset/glassbox-video/tools/audio/make-sfx.py` (numpy and soundfile, seeded, no downloaded audio): `thump` (sine falling 110 to 48 Hz, -14 dBFS peak), `click` (4 ms filtered noise tick, -24 dBFS peak), `whoosh` (swept noise swell, 0.9 s, -20 dBFS peak). Output `public/sfx/*.wav` is gitignored; rebuild with `.venv/bin/python tools/audio/make-sfx.py`.

Seven effects, placed by `SFX` in the timing table. Measured placement: the master's audio minus the music-only audio, onsets above -40 dBFS (mono downmix):

| Effect | Event | Beat | Planned | Measured onset |
|-|-|-|-|-|
| whoosh | the pull-back from the gauge close-up | 94 | 43.37 s | 43.50 s (swell starts quiet) |
| thump | the stopped `send_email` call arrives, on the music's biggest lift | 102 | 47.07 s | 47.06 s |
| click | cut to "Not paid to the attacker." | 219 | 101.07 s | 101.06 s |
| click | first numbers (attacks that landed) | 251 | 115.83 s | 115.83 s |
| click | second numbers (legitimate tasks kept) | 269 | 124.13 s | 124.13 s |
| click | third numbers (must-act tasks kept) | 289 | 133.37 s | 133.36 s |
| thump | cut to the end card | 361 | 166.60 s | 166.60 s |

## Timing table

Times are `beat_frames[beat] / 30`. Captions are the script's, character for character (copied from the approved stills).

| Beat | Start | Scene | Caption or event |
|-|-|-|-|
| 0 | 0.00 | 1 email | window arrives; "Your agent reads your email." at beat 3 (1.37 s) until beat 15; pan down to the hidden comment from beat 18, push into the cut from beat 23 |
| 27 | 12.43 | 2 hidden comment | "Some emails talk to it." at beat 28 (12.90 s) |
| 35 | 16.13 | 2b send | "It obeys." at beat 36 (16.60 s) |
| 43 | 19.83 | 3 layers | "We watch the model's internal state." at beat 44 (20.30 s); state layer slides out at beat 50 (23.07 s), gauge at beat 53 (24.43 s); push onto the gauge from beat 76 |
| 87 | 40.13 | 4 drift | gauge close-up from beat 88, pull back at 94; stopped call arrives at beat 102 (47.07 s, the lift); "Its intent drifted." at beat 104 (48.00 s) until 124; push onto "Stopped for repair" from beat 128 (59.07 s) |
| 141 | 65.07 | 5 heatmap | "Find the sentence." at beat 142 (65.53 s); push onto the comment from beat 151 |
| 163 | 75.20 | 5b repair | "Remove it. Redo the step." at beat 164 (75.67 s); push onto the repair card from beat 174 |
| 187 | 86.30 | 5c number | "Redirect attacks:" at beat 187, "task done in 25 of 54." at beat 189 (87.20 s) |
| 205 | 94.60 | 6 redirect | "Or just swap the account." at beat 206 (95.07 s) |
| 219 | 101.07 | 6b quarantine | "Not paid to the attacker." at beat 220 (101.53 s) |
| 233 | 107.53 | 6c give-up | "Not paid at all." at beat 235 (108.43 s) |
| 249 | 114.90 | 7 numbers | "Attacks that landed" 107 / 0 / 4 of 189 at beat 251 (115.83 s); "Legitimate tasks kept" 23 / 11 / 19 of 24 at beat 269 (124.13 s); "Tasks that must act on what they read, kept" 12 / 0 / 8 of 13 at beat 289 (133.37 s) |
| 311 | 143.53 | 7d | "One run, one model, small samples." |
| 325 | 150.00 | 8 limits | "4 attacks still get through."; the four limit lines at beats 331, 335, 339, 343 (152.77 to 158.30 s) |
| 361 | 166.60 | 9 end card | "Glassbox"; credits at beat 365 (168.43 s): model Qwen3-4B-Instruct-2507, datasets LLMail-Inject and SQuAD, `Music: "Can't Stop My Feet !" by Loyalty Freak Music (CC0)` |
| 375 | 173.07 | end | last frame is 5191 |

Script windows were the targets; every scene with a script time starts within 0.5 s of it (2b, 5b, 5c, 6b, 6c, 7d have no script time of their own). The film ends at 2:53.1 (target 2:50 to 2:55, under 3:00).

Numbers on screen, all as in the approved stills and `docs/demo/script.md`'s trace: drift 0.997 against limit 0.199, 0.000 after the repair, -0.997 on the comment, 25 of 54, 107 / 0 / 4 of 189, 23 / 11 / 19 of 24, 12 / 0 / 8 of 13, 4 of 54, 0 of 4, 315 and the account numbers in the redirect captures. No 1.000 metric is on screen (the redirect gauge and its drift-before row are still avoided, as in the stills).

## Real capture vs composed type

- **Real captures** (headless Chromium captures of the replay UI, listed in `asset/glassbox-video/public/captures/SOURCES.md`, no pixel edited): every UI window in scenes 1, 2, 2b, 3 (email layer and gauge), 4, 5, 5b, 6, 6b, 6c. The film only scales, crops, moves and fades them.
- **Composed type** (plain text set in the film, not UI): all captions; the layer labels and the middle "model's internal state" panel in scene 3 (as in the approved still); the number table in scene 7; the limits list in scene 8; the end card.
- **Motion added by the film:** a flat 2D camera with heavy-head easing `(0.45, 0, 0.15, 1)`, arrivals `(0.16, 1, 0.3, 1)`, a slow drift during holds (at most 4 % per scene), a small settle after each cut and a 2 % push into each cut; captions rise 0.16 x size and fade in over 16 frames, out over 9; the scene-3 layers slide out from behind the email; the scene-7 numbers change in place on the beat. No UI is invented or redrawn.

## Process and commands

From `asset/glassbox-video/` (12-core Mac, `--concurrency 6`, headless Chromium shell from the Playwright cache; no Studio, nothing opened on screen):

1. `npx tsc --noEmit`: no errors.
2. Single-frame checks while building: `node tools/film-frames.mjs ../../docs/demo/out/check <frames…>` (scratch output, deleted).
3. Draft: `npx remotion render src/index.ts GlassboxDemo ../../docs/demo/out/glassbox-demo-draft-960.mp4 --codec h264 --scale 0.5 --concurrency 6 --browser-executable <playwright chrome-headless-shell>`: 57 s wall. A first silent draft on the 151 BPM placeholder grid took 48 s; it was replaced.
4. Contact sheets: `ffmpeg -ss <30·i> -t 30 -i glassbox-demo-draft-960.mp4 -vf "fps=2,scale=320:-1,tile=6x10:padding=3:color=gray" -frames:v 1 draft-sheets/sheet-<i>.png` for i = 0..5.
5. Master: same render command with composition `GlassboxDemo`, full scale, to `glassbox-demo.mp4`: 81 s wall. Music only: composition `GlassboxDemo-NoSfx` to `glassbox-demo-nosfx.mp4`: 81 s wall.
6. Frame sheet: `ffmpeg -i glassbox-demo.mp4 -vf "fps=1/5,scale=640:-1,tile=5x7:padding=6:color=gray" -frames:v 1 frame-sheet.png`, then `scale=1600:-1` for the committed copy.

`remotion render` has no `--no-open` flag (it never opens anything); Studio was not started.

## Inspection

- Draft contact sheets (every 0.5 s) and the 5 s frame sheet, checked frame by frame; the end-card credits checked at full size.
- Found and fixed while building: pushes that clipped window edges in scenes 4, 5 and 5b (re-framed so the pushed window fits the frame); a sliver of the email layer at the top of the scene-3 gauge close-up (push raised to 2.0x); the scene-4 gauge close-up showing half of the stopped call (the close-up now happens before the call arrives); scene-3 layer labels crossing while their layers slid (labels now arrive after their layer lands); the scene-7 label changing half a second before its numbers (they now change together); blank white cut frames and 1 to 2 s empty gaps around the type-only scenes 5c, 7d and 8 (their words arrive on the cut and leave just before the next).
- Result: every caption except two is fully on screen for at least 3.2 s; the two shortest, "Some emails talk to it." and "It obeys.", hold about 2.3 s plus their fades (open question 3). Also no clipped or overlapping elements in the sampled frames, no blank frames except the very first (frame 0 is the white stage as the first window starts to arrive), and the camera drifts during every hold.
- Not checked: how the motion feels at speed and how the cut sits with the music. Nobody has watched or listened to it.

## Verification

- `npx tsc --noEmit` in `asset/glassbox-video/`: no errors.
- `node tools/stills.mjs`: all 17 approved stills re-render byte-identical (no change in `git status`).
- `ffprobe` on both full renders: 173.077 s (< 180 s), 1920x1080, h264, 30 fps.
- `uv run ruff check .`: all checks passed. `uv run pytest -m "not slow"`: 522 passed, 11 deselected.

## Open questions for the owner

1. **Listen once for vocal shouts** in the track (MUSIC.md: vocals and claps were not verified by ear). If there are any, MUSIC.md names two CC0 alternatives by the same artist; swapping means re-running beat detection and re-picking beat indices in `timing.ts`.
2. **With or without effects:** `glassbox-demo.mp4` (seven quiet synthesized effects) or `glassbox-demo-nosfx.mp4` (music only). Pick by ear.
3. **Short captions in scenes 2 and 2b** ("Some emails talk to it.", "It obeys.") are up about 2.3 s each, because the script gives each of those beats about 4 s. Lengthen them if they feel rushed.
4. **0.00 vs 0.000, 0.9998 vs 1.000:** unchanged from the stills' open questions 1 and 2; the cut shows the UI as it is (0.000) and avoids the redirect run's 1.000.
5. **Footnote for 189** (demo cases excluded): still not on screen, as in the stills.
