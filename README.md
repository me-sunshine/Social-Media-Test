# Product Video Generator

An automated, reusable product-video studio. Drop product photos into a folder;
get back a **30-second, 1080×1920, 30 fps MP4** for Instagram Reels and TikTok
with a premium, cinematic, minimalist look: a dark seamless studio, slow
deliberate camera moves, soft dissolves, light-sweep reveals, a restrained
film grade and an original score that follows the edit.

No descriptions, prompts, video editing or code changes are needed for ordinary use.

```
input/leather-bag/*.jpg   ──►   pvg watch   ──►   output/leather-bag/leather-bag.mp4
```

---

## Contents

1. [Quick start](#1-quick-start)
2. [Everyday workflow](#2-everyday-workflow)
3. [What the studio produces](#3-what-the-studio-produces)
4. [Installation](#4-installation)
5. [Folder structure](#5-folder-structure)
6. [Commands](#6-commands)
7. [How it works (architecture)](#7-how-it-works-architecture)
8. [Configuration](#8-configuration)
9. [The video template (design system)](#9-the-video-template-design-system)
10. [Music](#10-music)
11. [Branding (later)](#11-branding-later)
12. [Quality control](#12-quality-control)
13. [Photo guidelines](#13-photo-guidelines)
14. [Troubleshooting](#14-troubleshooting)
15. [Development & tests](#15-development--tests)

---

## 1. Quick start

```bash
git clone <this repo> && cd Social-Media-Test
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pvg doctor --download-models                            # checks everything, fetches the model once
pvg watch                                               # start the studio
```

Then create `input/my-product/`, copy the photos in, and the MP4 appears in
`output/my-product/` a few minutes later.

## 2. Everyday workflow

1. Open the `input/` folder.
2. Create a folder for the new product, e.g. `input/olive-bomber/`.
3. Drop the product photographs inside (JPG, JPEG, PNG or WEBP).
4. Wait. The studio waits until copying has finished, then analyses, renders and checks the video (typically 3 to 5 minutes).
5. Collect `output/olive-bomber/olive-bomber.mp4`.

Keep `pvg watch` running (in a terminal, or as a service: see
[Running as a service](#running-the-watcher-as-a-service)). If you add or
replace photos in a finished folder, the video is regenerated automatically.

To process folders manually instead of watching:

```bash
pvg render olive-bomber          # one product (always re-renders)
pvg render --all                 # every folder that is new or has changed
pvg render --all --force         # everything, e.g. after editing the template
```

## 3. What the studio produces

For each product folder, `output/<product>/` contains:

| File | Purpose |
|---|---|
| `<product>.mp4` | The finished video: H.264 High, yuv420p, BT.709, 1080×1920, 30 fps, AAC 48 kHz, faststart. |
| `poster.jpg` | Hero frame for the Reels/TikTok cover image. |
| `storyboard.jpg` | Contact sheet of every shot, for a quick review. |
| `report.json` | Analysis of every photo, storyboard, music credit/licence, QC results, timings. |
| `render.log` | Full log of this product's run. |
| `FAILED.md` | Only if no video could be made: a plain-language explanation and how to fix it. |

**Video structure** (adapted to the photos available):

| Section | Time | Content |
|---|---|---|
| Opening | 0–5 s | Hero photo emerges from black, rack focus to sharp, slow settle, a light sweep across the product. |
| Main | 5–24 s | Full-product angles (side, back, …) alternating with detail close-ups (dedicated close-up photos, plus automatic macro crops of pockets, logos, closures). Each shot has its own slow camera move. Soft-focus dissolves go into details; plain dissolves come out of them. |
| Closing | 24–30 s | Dip into the hero shot with a little more breathing room, a slow pull-back, a final light sweep, a hold, then a fade to black. |

There is no text, slogan or watermark unless you enable branding.

## 4. Installation

**Requirements**

- Python 3.10 or newer
- FFmpeg with libx264 (`ffmpeg` and `ffprobe` on PATH)
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
  - Windows: `winget install Gyan.FFmpeg`
- About 1 GB of disk for Python packages and the segmentation model, plus 4+ GB RAM

**Python packages** (`requirements.txt`)

| Package | Why |
|---|---|
| numpy, Pillow | Image analysis, compositing, grading |
| PyYAML | Settings and template files |
| rembg + onnxruntime | Local AI product isolation (ISNet / U2Net); free, runs offline after one model download (about 180 MB) |
| pytest | Tests (development only) |

`rembg` is optional. Without it the studio falls back to a classical
backdrop key (good for plain backgrounds), or to full-photo mode.

```bash
pip install -r requirements.txt
pip install -e .            # provides the `pvg` command
pvg doctor --download-models
```

You can always run commands without installing via `python -m pvg …` (with
`PYTHONPATH=src`).

## 5. Folder structure

```
.
├── config/
│   └── settings.yaml        ← the ONE place for settings and branding
├── templates/
│   └── cinematic.yaml       ← the creative design system (structure, camera, look)
├── input/                   ← you create one folder per product here
│   └── product-001/  *.jpg
├── output/                  ← finished videos + reports (one folder per product)
│   └── product-001/  product-001.mp4  poster.jpg  storyboard.jpg  report.json  render.log
├── assets/
│   ├── music/               ← your licensed tracks + library.yaml
│   ├── fonts/               ← brand fonts (for branding, later)
│   └── branding/            ← logo, intro/outro clips (later)
├── logs/                    ← studio.log (rotating), watcher lock
├── src/pvg/                 ← the engine
│   ├── cli.py               commands
│   ├── watcher.py           folder monitoring
│   ├── pipeline.py          one product: analyse → plan → render → music → mux → QC → publish
│   ├── analysis.py          photo quality, isolation, view type, hero choice, detail finding
│   ├── segmentation.py      product mattes (rembg / classic key) + edge clean-up
│   ├── planner.py           storyboard: shot order, framing, timing, transitions
│   ├── renderer.py          frame compositor + FFmpeg encoder
│   ├── look.py              normalisation, colour grade, backdrop, vignette, grain
│   ├── branding.py          end card, intro/outro clips
│   ├── qc.py                automated quality control
│   └── audio/
│       ├── music.py         library selection, licence guard, mixing, mux
│       └── synth.py         original generative score
├── tests/                   ← pytest suite (synthetic photos, fast)
└── docs/ARCHITECTURE.md     ← deeper technical notes
```

`input/`, `output/`, `logs/` and your media are git-ignored: photos, videos and
licensed music never end up in the repository.

## 6. Commands

| Command | What it does |
|---|---|
| `pvg watch` | Monitor `input/` and render new or changed product folders automatically. |
| `pvg watch --once` | Process anything pending, then exit (good for cron or scheduled tasks). |
| `pvg render <product> [...]` | Render the named folder(s) now. |
| `pvg render --all [--force]` | Render all folders that need it (or all of them, with `--force`). |
| `pvg analyze <product> [--json]` | Show the photo analysis and planned storyboard without rendering. |
| `pvg qc <video.mp4>` | Run the quality checks on any video. |
| `pvg doctor [--download-models]` | Verify FFmpeg, packages, folders, music library and branding. |
| `pvg -v …` | Verbose (debug) console output. |

The `make` shortcuts work too: `make install`, `make watch`, `make render`, `make test`.

### Running the watcher as a service

- **macOS / Linux (simple):** `nohup pvg watch > logs/watch.out 2>&1 &`
- **Linux (systemd user service):** create `~/.config/systemd/user/pvg.service`:

  ```ini
  [Unit]
  Description=Product Video Generator
  [Service]
  WorkingDirectory=/path/to/Social-Media-Test
  ExecStart=/path/to/Social-Media-Test/.venv/bin/pvg watch
  Restart=on-failure
  [Install]
  WantedBy=default.target
  ```
  then `systemctl --user enable --now pvg`.
- **Windows:** Task Scheduler → "At log on" → `C:\path\.venv\Scripts\pvg.exe watch`, "Start in" the project folder.

Only one watcher can run at a time (`logs/watch.lock`).

## 7. How it works (architecture)

```
 input/<product>/  ──►  watcher (poll + settle + fingerprint)
                              │
                              ▼
                      pipeline.process_product
   ┌──────────────┬───────────┴─────────┬──────────────┬─────────┬──────┐
   ▼              ▼                     ▼              ▼         ▼      ▼
 analysis      planner               renderer        music      mux     qc
 quality,      template → shot list  multi-process   library    FFmpeg  ffprobe,
 isolation,    (order, framing,      compositor →    or score   fades,  decode,
 hero, details  moves, transitions)  FFmpeg x264     (synth)    LUFS    black…
                                                                          │
                                         output/<product>/<product>.mp4 ◄─┘ (only if QC passes)
```

1. **Watcher.** Scans `input/` every few seconds. A folder is rendered once its photo
   fingerprint (names, sizes, modification times) has been stable for `settle_seconds`
   and differs from the last run recorded in `output/<product>/report.json`.
2. **Analysis** (`analysis.py`, `segmentation.py`). For each photo it records resolution,
   sharpness (Laplacian variance), exposure, a perceptual hash (to skip duplicates), a
   product matte, a body bounding box (stands and poles ignored), view type (full product
   or close-up), silhouette symmetry and detail density. These combine into a **hero
   score**. It also finds **detail regions**: windows dense in edges and colour accents
   that lie on the product material (pockets, zips, logos, stitching). It then
   white-balances, matches exposure across photos, and applies the shared colour grade.
   If the set is too weak (too few usable photos, all blurry or low-res, no full-product
   view) it stops with an explanation instead of producing a poor video.
3. **Planner** (`planner.py`). Applies the template: the hero (front) opens and closes.
   With `structure.main.order: turn` (default) the other angles follow straight after the
   front, as a slow turn around the product (front → side → back, the ghost-mannequin /
   360° convention used for outerwear), then the close-ups, with any remaining angle woven
   between them (`alternate` interleaves angle, detail, angle…). Transition types depend on
   the cut (wide→close soft focus, close→wide dissolve, a dip into the finale). Timing is
   built from cut points so sections land on the template's 5 s / 24 s marks. The plan is
   deterministic: the same photos always give the same video.
4. **Renderer** (`renderer.py`, `look.py`). Each frame is composed in floating point:
   a seamless studio backdrop chosen to **contrast** with the product (dark and mid-tone
   products such as olive, navy or black outerwear go on a warm off-white sweep; light
   products go on a dark graphite studio), a soft shadow, the isolated product (display
   stand pole hidden, for a floating ghost-mannequin look)
   with an eased camera move (and backdrop parallax), light sweep, rack focus, transition,
   fades, vignette, film grain and dither. Frames are rendered on all CPU cores and piped
   straight into FFmpeg (x264, `-tune film`, AQ for clean gradients, BT.709).
   Sources are pre-scaled with Lanczos so motion never aliases or shimmers.
5. **Music** (`audio/`). Picks a licensed library track, or composes an original score
   whose chord changes, swells and notes land on the picture cuts.
6. **Mux + QC + publish.** Fades, loudness normalisation to −15 LUFS / −1.5 dBTP, AAC,
   faststart, then automated checks. Only a passing video is moved into the output folder.

**Technology choices.** Python with numpy/Pillow gives full, deterministic control
over every pixel and runs anywhere. FFmpeg is the standard for encoding and inspecting
video. Isolation uses free local ONNX models, so there are no API keys and no per-video
cost. External AI services were deliberately avoided: a vision API for photo analysis
would cost roughly $0.01–0.05 per product, and AI music services often restrict
commercial use. Both can be added later without changing the workflow.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 8. Configuration

Everything lives in **`config/settings.yaml`** (commented line by line). Highlights:

| Setting | Default | Meaning |
|---|---|---|
| `template` | `cinematic` | Which file in `templates/` defines the creative style |
| `video.duration` / `fps` / `width` / `height` | 30 / 30 / 1080 / 1920 | Delivery format |
| `video.encoder.crf` / `preset` | 16 / slow | Quality vs. speed (`preset: medium` renders faster) |
| `analysis.segmentation` | `auto` | `auto` / `rembg` / `classic` / `none` |
| `analysis.min_images` | 2 | Fewer usable photos → explained refusal |
| `analysis.require_full_view` | true | Need one photo showing the whole product |
| `analysis.min_short_side`, `min_sharpness` | 700 px, 12 | Rejection thresholds |
| `music.mode` | `auto` | `auto` / `library` / `generative` / `none` |
| `music.loudness_lufs` | −15 | Integrated loudness target |
| `branding.*` | disabled | See [Branding](#11-branding-later) |
| `watch.poll_seconds` / `settle_seconds` | 5 / 10 | Folder monitoring behaviour |
| `qc.*` | | Quality-control tolerances |
| `render.workers` | auto | CPU cores used for rendering |

You can keep an alternative settings file and pass it with `pvg --config path/to/other.yaml …`.

## 9. The video template (design system)

`templates/cinematic.yaml` is the creative rulebook that keeps every video
consistent. The planner adapts it to the photos but never invents a new style.

| Section | Controls |
|---|---|
| `structure` | Opening and closing lengths; relative screen time of angles vs. details; min/max shot length; how many details |
| `transitions` | Fade-in/out lengths and the transition used for each kind of cut (`dissolve`, `soft_focus`, `dip`) |
| `camera` | Easing curve, parallax amount, reveal/hero moves, and the cycle of moves for angles and details (`zoom: [start, end]`, `pan` in frame fractions) |
| `framing` | Reels/TikTok UI safe zones, product size, detail zoom, maximum upscale (sharpness guard) |
| `look` | Backdrop (`auto` contrast rule / `dark` / `light`, paper colour, tint, spotlight), per-studio overrides (`look.modes.light` / `.dark`: vignette, shadow, grain…), stand removal, photo normalisation, colour grade (contrast, saturation, warmth), shadow, vignette, grain, rack focus, light sweeps |
| `music` | Moods used to pick library tracks; keys used by the generative score |

**To modify the style:** edit values (for example `camera.wide_moves`, or
`look.grade.contrast`), then `pvg render <product> --force` to preview. **To create
a variant:** copy the file (e.g. `templates/noir.yaml`, with `look.backdrop.mode:
dark`) and set `template: bright` in settings. Keep moves subtle: zoom ranges of
about 5–10 % and pans of 2–3 % of the frame are what makes it feel premium.

## 10. Music

**Default: an original score per video.** With no licensed tracks in the library,
the studio composes an ambient, cinematic piece for each product (deterministic per
folder name). The swell sits under the reveal, soft notes land on each cut, and the
final chord resolves on the hero shot. It is generated by this software, so there are
no third-party rights and nothing to trigger Content ID or music claims.

**Using your own licensed music:**

1. Put the file in `assets/music/` (mp3, wav, m4a, aac, flac or ogg).
2. Declare it in `assets/music/library.yaml`:

   ```yaml
   tracks:
     - file: calm-horizon.mp3
       title: Calm Horizon
       artist: Example Artist
       license: "Artlist Social license #12345"
       license_url: https://artlist.io/license
       commercial_use: true        # you confirm the licence covers commercial social use
       moods: [cinematic, ambient, elegant]
       start: 8.0                  # optional start offset (s)
       preferred: false            # optional: always prefer this track
   ```

Tracks without `commercial_use: true` and a `license` are never used, and neither
are undeclared files (`pvg doctor` lists them). Selection prefers tracks matching the
template's moods, then picks one deterministically per product. The chosen
track and its licence are recorded in `report.json`. Set `music.mode` to `library`
for library-only, `generative` to always compose, or `none` for silent videos.

Good sources for licences that cover commercial social use: Artlist, Epidemic
Sound, Musicbed, Soundstripe. Check that the plan covers *commercial* use on
Instagram and TikTok. Platform "trending sounds" are generally **not** licensed
for business accounts.

## 11. Branding (later)

Branding is **off** and nothing brand-related is hard-coded. Everything is in the
`branding:` block of `config/settings.yaml`:

```yaml
branding:
  enabled: true
  logo: assets/branding/logo.png        # transparent PNG, light version for dark backdrop
  colors:
    backdrop: "#141416"                 # optional: force the studio backdrop colour
  fonts:
    primary: assets/fonts/Inter-Medium.ttf
  website: example.com
  social_handles: {instagram: "@yourbrand", tiktok: "@yourbrand"}
  intro: {clip: assets/branding/intro.mp4}    # optional, prepended
  outro:
    clip: null                                # optional, appended
    end_card:
      enabled: true                           # logo + website + handles fade in at the end
      duration: 2.5
```

- **End card:** the final seconds crossfade from the hero shot to the studio backdrop with your logo and text.
- **Intro/outro clips:** any format; they are scaled to 1080×1920 and joined. The product film is shortened automatically so the total stays at 30 s.
- **Brand colour backdrop:** `colors.backdrop` replaces the automatic product-tinted backdrop.

Then re-render with `pvg render --all --force`.

## 12. Quality control

Every video is checked before it is published to `output/`:

| Check | Rule |
|---|---|
| Duration | 30 s ± 1.5 s |
| Resolution / aspect | exactly 1080×1920, 9:16 |
| Frame rate | 30 fps constant |
| Encoding | MP4, H.264, yuv420p |
| Playable | full decode with zero errors |
| Black frames | none outside the intentional fade-in/out (FFmpeg `blackdetect`) |
| Empty frames | no flat or blank frames during rendering |
| Audio | AAC present, same length as the video, not silent, not clipping (when music is used) |

If a check fails, the file goes to `output/<product>/_rejected/`, the reasons go to
`FAILED.md` and `render.log`, and nothing is published.

## 13. Photo guidelines

The studio works with whatever you provide, but these give the best results:

- **3–8 photos:** a front view (becomes the hero), side and back views, plus 1–3 close-ups of details.
- Whole product visible with some space around it for the angle shots; a plain background helps isolation.
- Sharp focus, even light, original camera files (not screenshots).
- Portrait orientation suits 9:16 best; landscape works too.

The studio **refuses with an explanation** (in `FAILED.md`) when there are fewer than
2 usable photos, when every photo is blurry, under-exposed or too small, or when no
photo shows the whole product. Near-duplicate photos are skipped automatically.

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| `pvg: command not found` | Activate the venv, or run `pip install -e .`; alternatively `PYTHONPATH=src python -m pvg …` |
| `ffmpeg not found` / no libx264 | Install FFmpeg (see Installation); `pvg doctor` confirms |
| Nothing happens after dropping photos | Is `pvg watch` running? It waits `settle_seconds` after the last file change. Check `logs/studio.log` |
| `FAILED.md` says photos insufficient | Follow its "How to fix" list; the video regenerates when photos change |
| Product edges look wrong / parts missing | Try `analysis.rembg_model: u2net`, shoot on a plainer background, or set `analysis.segmentation: none` for full-photo mode |
| First run is slow / downloading | The segmentation model (~180 MB) downloads once; run `pvg doctor --download-models` ahead of time |
| Rendering is slow | Set `video.encoder.preset: medium` and make sure `render.workers` is `auto`; a 4-core machine needs about 3 minutes per video |
| "Another watcher is already running" | Stop the other one, or delete `logs/watch.lock` if it crashed |
| Video was not regenerated after editing settings | Settings changes don't trigger re-renders; run `pvg render --all --force` |
| Want to inspect intermediates | `render.keep_work_files: true` keeps `output/<product>/.work/` |

Logs: `logs/studio.log` (everything, rotating) and `output/<product>/render.log` (one run).

## 15. Development & tests

```bash
pip install -r requirements.txt
make test            # or: pytest -q
```

The tests generate synthetic product photos and run the whole pipeline at low
resolution (analysis, refusals, duplicate handling, planner timing, music licence
guard, render, mux, QC and watcher change detection) in under a minute, with no model download.

License: MIT (see `LICENSE`).
