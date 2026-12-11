# MLflow Wrapped

A Spotify-Wrapped-style year-in-review video for MLflow, rendered from real
GitHub, YouTube and PyPI data. Vertical 1080x1920, 1:55, built for the LinkedIn
feed and YouTube Shorts.

Modelled on the [Apache Spark Wrapped 2026][spark] post: one headline stat, a
handful of highlight beats, named shoutouts, and a teaser close. The craft is
about 20% animation and 80% getting the data and the copy right.

[spark]: https://www.linkedin.com/feed/update/urn:li:activity:7536772974406971393

## Layout

```
mlflow_wrapped/
  stats/
    mlflow_wrapped_stats.py   # GitHub: PRs, authors, reviewers, releases, commit hours
    mlflow_youtube_stats.py   # YouTube: webinars, meetups, ambassadors, series, shorts
    mlflow_pypi_stats.py      # PyPI: downloads, YoY, all-time, installer split
    build_wrapped.py          # merges all three into the video's payload
    cache/                    # raw pulls, so reruns are cheap (gitignored)
    out/                      # stats JSON + fact sheets for human review
  video/
    src/
      theme.ts                # validated palette + mark specs
      data.ts                 # the payload's TypeScript contract
      Wrapped.tsx             # the running order (13 scenes, retime here)
      Root.tsx                # composition registration
      scenes/index.tsx        # the 13 scenes, one component each
      components/             # Scene frame, hero number, charts, name wall
    public/
      wrapped-<year>.json     # the payload the video renders
      brand/                  # official MLflow logo SVGs + provenance NOTICE
```

## Running it

Needs the `gh` CLI logged in (`gh auth login`), Python 3.11+, and Node 20+.
The Python side is stdlib-only -- no `uv sync` needed for this directory.

```bash
cd mlflow_wrapped/stats

# 1. Pull the data. All three cache aggressively; rerun freely.
python3 mlflow_wrapped_stats.py --year 2026
python3 mlflow_youtube_stats.py --year 2026
python3 mlflow_pypi_stats.py --year 2026

# 2. READ THE FACT SHEET. This is not optional -- see "Verify first" below.
open out/wrapped-factsheet-2026.md   # written by step 3; or read the two halves now

# 3. Merge into the video payload.
python3 build_wrapped.py --year 2026

# 4. Preview in the browser, scrub scene by scene.
cd ../video && npm install && npm run dev

# 5. Render.
npm run render                       # -> out/mlflow-wrapped.mp4
npm run still                        # -> out/cover.png, a thumbnail
```

### Rendering a different year

`defaultProps` holds the checked-in payload, so the commands above need no
arguments. For another year, wrap the payload under a `data` key, because `data`
is the composition's only prop and Remotion shallow-merges input props over
`defaultProps`:

```bash
cd video
python3 -c "import json,sys; \
  json.dump({'data': json.load(open('../stats/out/../video/public/wrapped-2027.json'))}, \
  open('/tmp/props.json','w'))"
npx remotion render Wrapped out/2027.mp4 --props=/tmp/props.json
```

Simpler alternative: point `src/data.ts` at the new file and re-render.

## Verify first

Every number in the video is machine-pulled, and the pullers are not infallible.
`stats/out/wrapped-factsheet-<year>.md` exists so a human signs off before
anything renders. Specifically:

- **Names.** The video names all 351 first-time contributors, scrolling. Check
  they are people rather than app accounts. The GitHub puller filters bots by
  GraphQL `__typename` plus a backup denylist, because `mlflow/mlflow` has review
  apps (`mlflow-review`, `nailaopus`) whose logins carry no `[bot]` suffix and
  which 404 on `/users/<login>`. A new one will not be caught automatically.
  The top-author and top-reviewer shoutout scenes were removed, so the
  first-timer list is now the only place individuals appear on screen. The fact
  sheet still reports the shoutout rankings if you want them for a written post.
- **`new_maintainers` is empty on purpose.** Who joined the maintainer group is
  not derivable from the public API. Fill it in by hand from the MLflow
  maintainers list if you want that beat.
- **Notable PRs.** The raw maxima are vendoring and backport churn, not human
  achievements, so the puller reports the top five of each and leaves the choice
  to you. Nothing from that list is in the video by default.
- **YouTube counts overlap.** A video in two playlists counts in both programme
  buckets. Never sum the programme column.
- **Watch for `MISMATCH`** in the YouTube run log -- it means a playlist's
  advertised count differs from what the page returned, usually a private or
  deleted video. `MLflow A-Z Series` currently advertises 9 and resolves 8.
- **View counts are "as of now"**, not end-of-year.
- **Never sum the three PyPI packages.** The released `mlflow` declares
  `mlflow-skinny` and `mlflow-tracing` as dependencies (see
  `pyproject.release.toml` in `mlflow/mlflow`), so one `pip install mlflow`
  writes a download row for all three. Adding them gives ~951M against a real
  figure of 362M -- a 2.6x overcount. The puller emits no cross-package total and
  the video shows only the `mlflow` package for exactly this reason.
- **Downloads are file fetches, not people.** CI re-installs, Docker builds and
  mirrors all count. It measures reach.
- **2026 ended below its own peak.** The per-day install rate dropped 45.7% at
  September and stayed there, so the annual total is up 57.8% while the year did
  *not* end on momentum. All of PyPI dipped in the same period, so the cause is at
  least partly ecosystem-wide. `trend_warning` in `pypi-2026.json` carries this so
  nobody writes an "accelerating growth" line over a decline.

## The first-timers scene

All 351 names appear, scrolled, with no "+ N more". That is why the scene runs
420 frames rather than 270 -- the scroll has to carry the full list past the
viewport at a readable pace.

Two things in `ScrollingNameWall.tsx` are load-bearing:

- The layout is a **fixed grid**, not wrapping flex, so the scroll distance can be
  computed from `ceil(names / 4) * ROW_PITCH` rather than measured from the DOM.
  No layout read, no race, identical output every render.
- The scroll travels `contentHeight - viewportHeight + FADE_H`. Stopping at the
  viewport edge left the last three handles sitting inside the bottom mask
  gradient, dimmed -- which defeats the point of naming everyone.

Font size is derived from the longest handle (21 characters in the 2026 list) so
nothing clips. If a future year brings a longer handle, the size adapts.

## Pacing

13 scenes, 3,450 frames at 30fps. Durations live in one array in
`src/Wrapped.tsx` -- retime there and the composition length follows.

They are cut close to the point each scene's animation lands, so the thing keeps
moving in a feed. **Before tightening them further, check the stagger maths in the
chart components.** The slowest inner animation is the 24-hour histogram's
staggered grow, which finishes at frame 111; the shortest scene carrying an
animation like that is 210 frames. A scene that cuts before its bars finish
growing reads as broken, not as fast.

## Branding

`video/public/brand/` holds the official lockups copied verbatim from
[`mlflow/mlflow/assets`](https://github.com/mlflow/mlflow/tree/master/assets),
with a `NOTICE.md` recording where they came from. They are loaded as `<Img>`
rather than retyped into JSX paths -- hand-transcribing path data is a silent way
to ship a subtly wrong logo.

- `logo-white.svg` is the one in use: white wordmark, two-tone mark, made for a
  dark surface. It appears as the title lockup, the outro, and a 42%-opacity
  watermark on every content scene.
- `github-star-fill-24.svg` is GitHub's `star-fill-24` from
  [primer/octicons](https://github.com/primer/octicons), MIT. The outro pairs a
  single animated star with the count -- `star 29.2K` -- the same idiom GitHub
  uses beside a repo.
- The title's year uses a `#0194E2 -> #43C9ED` gradient, the same two tones as the
  logo's arcs.
- The outro's star is animated vector, **not a GIF**. A GIF is capped at 256
  colours and bands against the dark gradient, softens when scaled to 1080px, and
  adds a third-party asset to licence.
- It is **one** star, because that is what GitHub shows beside a count. A row of
  five same-size stars reads as a 5-star *rating* instead.
- A counting number keeps the unit of its destination (`0.0K -> 29.2K`), rather
  than reformatting per frame. Without that, the star count walked
  `6,229 -> 12.4K -> 29.2K` and the all-time download figure walked commas, then
  K, then M, then B, mid-animation. See `compactLockedTo` in `theme.ts`.

## Download data: where it comes from

pypistats.org only retains ~180 days, so it cannot answer "all of 2026". The
primary source is the **ClickHouse public PyPI dataset**, a mirror of BigQuery's
`bigquery-public-data.pypi.file_downloads` with full history, queried as the
public read-only `play` user -- a published demo account, not a credential, so
there is nothing to configure and no token is read.

pypistats is still used, as a cross-check over the window both sources cover. The
run **fails** if they disagree by more than 5%. At the time of writing they sit
1.0% apart (180.4M vs 178.6M), which is the expected gap: pypistats excludes
mirror traffic and this dataset counts it, and for MLflow mirrors are well under
0.1% of volume.

## The year-over-year delta

Growth figures are badges, not sublabels: `▲ 54%` on the headline and `▲ 57.8%`
on downloads, in status-good green, counting up after the main number settles,
with the prior-year comparison left muted underneath. They used to sit inside
`BigNumber`'s 36px muted sublabel, which made the strongest number on each slide
the least visible thing on it.

The headline chip is 92px and the downloads chip 72px. That gap is deliberate --
same treatment, different rank. Matching them would flatten the hierarchy
between the hero number and a second beat.

Three constraints are baked into `DeltaChip.tsx`:

- **Green is the status colour, not a palette choice.** The stat-tile contract
  sets a delta's colour by direction x whether up is good, which fixes it at
  `#0ca30c` in dark mode. It is reserved: never reuse it as a series colour.
- **The arrow and the `%` are required.** Against brand blue the green is a
  comfortable ΔE 28.1 under normal vision but only **ΔE 5.7 under tritanopia**,
  below the floor. Shape and label are what carry the meaning there. Do not drop
  them to tidy the layout. The triangle is inline SVG rather than a `▲` glyph so
  it renders the same whatever font the host resolves.
- **Amber would be wrong.** It is the caution hue, and this video already uses it
  for lines *removed*. A positive growth stat in amber reads as a warning.

Two further details:

- **The chip keeps the source's precision.** It formats to one decimal when the
  input has one and to an integer when it does not, because GitHub's YoY is a
  whole number (54) while PyPI's is not (57.8). A single `Math.round` turned the
  downloads delta into "58%" -- small, but it restates a published figure.
- **The chip sits inside a `display: flex` wrapper.** As a direct child of the
  scene's flex column it stretched full width and read as a progress bar.

On the downloads scene the all-time figure is delayed to frame 96 so the cascade
is count, then delta, then all-time. At its earlier 34 it was counting while the
delta was still arriving.

## Colour and chart decisions

`video/src/theme.ts` carries the palette. It was validated with a script rather
than chosen by eye, and two of the results are worth not undoing:

- MLflow's brand blue `#0194E2` and the common chart blue `#3987e5` are only
  ΔE 3.8 apart under normal vision. They cannot both be data series -- they read
  as the same colour. Brand blue is the only blue here.
- **The logo's cyan `#43C9ED` is decorative only and never encodes data.** It is
  tempting precisely because it passes the CVD check (ΔE 15.4 from brand blue),
  but it sits at OKLCH L 0.779, outside the 0.48-0.67 band a mark needs on a dark
  surface. As a series colour it outshouts every real value on screen. It is
  allowed on the logo, the title type and the backdrop glow.
- The bar ramp is one hue with monotone lightness and ΔL >= 0.06 between steps.
  A four-step version failed: two of its steps were ΔL 0.049 apart.
- The 24-hour histogram's sequential ramp runs **dark to bright** as counts rise.
  That is inverted from a light-surface ramp on purpose: on a dark surface the
  step nearest the surface has to mean "near zero", or the 4am lull becomes the
  loudest thing on screen.
- Single-series charts carry no legend -- the scene title names what is plotted.
  The one two-series chart (programmes, this year vs all time) has a legend and
  direct labels, so identity never rests on colour alone.
- A video cannot have a hover layer. The fact sheet is the table view.

Mark specs (bar thickness, radius, gaps) are defined for a chart read in a
browser, so `theme.ts` scales them by `SCALE = 1080/390` -- the ratio between the
render buffer and the roughly 390pt a phone actually shows. A literal 24px bar
would render as a hairline at this size.

## Before you publish

- **Burn in captions.** LinkedIn autoplays muted.
- **Music needs a licence.** Use a cleared library, not a trending audio clip.
- **Run the names past the maintainers.** A misspelled shoutout is worse than no
  shoutout.
