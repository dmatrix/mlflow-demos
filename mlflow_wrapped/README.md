# MLflow Wrapped

A Spotify-Wrapped-style year-in-review video for MLflow, rendered from real
GitHub and YouTube data. Vertical 1080x1920, ~2:55, built for the LinkedIn feed
and YouTube Shorts.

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
    build_wrapped.py          # merges both into the video's payload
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
```

## Running it

Needs the `gh` CLI logged in (`gh auth login`), Python 3.11+, and Node 20+.
The Python side is stdlib-only -- no `uv sync` needed for this directory.

```bash
cd mlflow_wrapped/stats

# 1. Pull the data. Both cache aggressively; rerun freely.
python3 mlflow_wrapped_stats.py --year 2026
python3 mlflow_youtube_stats.py --year 2026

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

- **Names.** The video calls out individual contributors. Check the spelling, and
  check they are people rather than app accounts. The GitHub puller filters bots
  by GraphQL `__typename` plus a backup denylist, because `mlflow/mlflow` has
  review apps (`mlflow-review`, `nailaopus`) whose logins carry no `[bot]` suffix
  and which 404 on `/users/<login>`. A new one will not be caught automatically.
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

## Colour and chart decisions

`video/src/theme.ts` carries the palette. It was validated with a script rather
than chosen by eye, and two of the results are worth not undoing:

- MLflow's brand blue `#0194E2` and the common chart blue `#3987e5` are only
  ΔE 3.8 apart under normal vision. They cannot both be data series -- they read
  as the same colour. Brand blue is the only blue here.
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
