#!/usr/bin/env python3
"""Merge the GitHub and YouTube pulls into one scene-ready payload for the video.

Run the two pullers first, then this:

    python3 mlflow_wrapped_stats.py  --year 2026
    python3 mlflow_youtube_stats.py  --year 2026
    python3 mlflow_pypi_stats.py     --year 2026
    python3 build_wrapped.py         --year 2026

Output:
    ../video/public/wrapped-<year>.json   consumed by the Remotion composition
    out/wrapped-factsheet-<year>.md       both fact sheets, side by side

This step deliberately does no fetching. It only reshapes verified numbers, so the
thing the video renders is exactly the thing you reviewed in the fact sheets.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
VIDEO_PUBLIC = HERE.parent / "video" / "public"

# How many names each shoutout scene can show without turning into a wall of text.
TOP_N_REVIEWERS = 6
TOP_N_AUTHORS = 6
# Every first-time contributor is named. The scene scrolls the full list rather
# than truncating it, so there is no "+ N more" and nobody is left off. None means
# no cap; set an integer only if you deliberately want a truncated wall back.
FIRST_TIMER_WALL: int | None = None


# Installer names worth naming on screen. "unknown" is a real bucket in the data
# but says nothing to a viewer, and the long tail is rounding error.
NAMED_INSTALLERS = ["pip", "uv", "poetry", "Bazel", "Nexus"]


def downloads_block(pypi: dict) -> dict:
    """Shape the PyPI pull for the video.

    Carries only the `mlflow` package's figures. The other two distributions are
    deliberately left out: `mlflow` depends on both, so putting three numbers on
    screen invites a viewer to add them, which triple-counts one install.
    """
    h = pypi["headline"]
    inst = pypi["installers"]
    tw = pypi["trend_warning"]
    by_inst = inst["by_installer"]
    return {
        "package": h["package"],
        "this_year": h["downloads"],
        "prior_year": h["prior_year_same_window"],
        "yoy_growth_pct": h["yoy_growth_pct"],
        "all_time": h["all_time"],
        "first_seen_year": (h["first_seen"] or "")[:4],
        "by_month": pypi["packages"]["mlflow"]["by_month"],
        "uv_share_pct": inst["uv_share_pct"],
        "installers": [{"label": name, "count": by_inst[name]}
                       for name in NAMED_INSTALLERS if by_inst.get(name)],
        # Surfaced so the beat can be re-checked, and so nobody writes a
        # "momentum" line over a year that stepped down in H2.
        "largest_monthly_drop_pct": tw["largest_month_over_month_drop_pct"],
        "largest_monthly_drop_month": tw["month"],
    }


def version_span(tags: list[str]) -> dict:
    """Lowest and highest version on the newest major line.

    Publish order is the wrong thing to show as a range: MLflow cut a v2.11.5
    backport in the middle of 2026, so "first to last by date" came out as
    "v3.9.0 to v3.8.2". Sorting by version and staying on one major line gives a
    range that actually reads as a progression. Off-line backports are reported
    separately rather than silently dropped.
    """
    parsed = []
    for t in tags:
        try:
            parsed.append((tuple(int(x) for x in t.lstrip("v").split(".")), t))
        except ValueError:
            continue
    if not parsed:
        return {"release_first": None, "release_last": None, "release_backports": []}
    parsed.sort()
    newest_major = parsed[-1][0][0]
    on_line = [t for v, t in parsed if v[0] == newest_major]
    off_line = [t for v, t in parsed if v[0] != newest_major]
    return {"release_first": on_line[0],
            "release_last": on_line[-1],
            "release_backports": off_line}


def load(path: pathlib.Path) -> dict:
    if not path.exists():
        print(f"error: {path.name} is missing -- run the pullers first", file=sys.stderr)
        raise SystemExit(1)
    return json.loads(path.read_text())


def build(year: int) -> dict:
    gh = load(OUT_DIR / f"stats-{year}.json")
    yt = load(OUT_DIR / f"youtube-{year}.json")
    pypi = load(OUT_DIR / f"pypi-{year}.json")

    g, p, r = gh["headline"], gh["people"], gh["rhythm"]
    y = yt["headline"]
    prog = yt["by_programme"]

    hours = r["commits_by_local_hour"]
    peak_hour = max(hours, key=lambda h: hours[h])

    return {
        "meta": {
            "year": year,
            "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "github_window": gh["meta"]["window"],
            "sources": [gh["meta"]["source"], yt["meta"]["source"],
                        pypi["meta"]["source"]],
            "verify_before_publishing": (
                "Every number here is machine-pulled. Read "
                f"out/wrapped-factsheet-{year}.md and confirm the names and the "
                "framing before this renders to anything public."
            ),
        },
        "code": {
            "merged_prs": g["merged_prs"],
            "merged_prs_prior_year": g["merged_prs_prior_year_same_window"],
            "yoy_growth_pct": g["yoy_growth_pct"],
            "authors": g["distinct_human_authors"],
            "first_timers": g["first_time_contributors"],
            "releases": g["stable_releases"],
            **version_span(gh["releases"]["stable"]),
            "lines_added": g["lines_added"],
            "lines_removed": g["lines_removed"],
            "stars": gh["repo_today"]["stars"],
            "forks": gh["repo_today"]["forks"],
        },
        "rhythm": {
            "prs_by_month": r["prs_by_month"],
            "busiest_month": r["busiest_month"],
            "commits_by_local_hour": hours,
            "peak_local_hour": int(peak_hour),
            "midnight_commits": r["commits_in_midnight_hour"],
            "small_hours_commits": r["commits_between_midnight_and_5am"],
        },
        "people": {
            "top_reviewers": p["top_reviewers"][:TOP_N_REVIEWERS],
            "top_authors": p["top_authors"][:TOP_N_AUTHORS],
            "first_timer_wall": (p["first_time_contributors"][:FIRST_TIMER_WALL]
                                if FIRST_TIMER_WALL else
                                p["first_time_contributors"]),
            "first_timer_total": g["first_time_contributors"],
            "new_maintainers": p["new_maintainers"],
        },
        "video": {
            "subscribers": yt["channel"]["subscribers_label"],
            "published": y["videos_published"],
            "views": y["total_views_of_this_years_videos"],
            "minutes": y["total_minutes_published"],
            "busiest_month": yt["rhythm"]["busiest_month"],
            "programmes": [
                {"label": "Community meetups", "year": y["community_meetups"],
                 "all_time": y["community_meetups_all_time"]},
                {"label": "Ambassador videos", "year": y["ambassador_videos"],
                 "all_time": y["ambassador_videos_all_time"]},
                {"label": "Webinars", "year": y["webinars"],
                 "all_time": y["webinars_all_time"]},
                {"label": "Tutorials & series",
                 "year": prog.get("tutorials_and_series", {}).get("videos_this_year", 0),
                 "all_time": prog.get("tutorials_and_series", {}).get("videos_all_time", 0)},
                {"label": "Shorts",
                 "year": prog.get("shorts", {}).get("videos_this_year", 0),
                 "all_time": prog.get("shorts", {}).get("videos_all_time", 0)},
                {"label": "Podcasts",
                 "year": prog.get("podcasts", {}).get("videos_this_year", 0),
                 "all_time": prog.get("podcasts", {}).get("videos_all_time", 0)},
            ],
            "top_video": (yt["top_viewed"] or [{}])[0],
        },
        "downloads": downloads_block(pypi),
    }


def factsheet_bundle(year: int) -> str:
    parts = [(OUT_DIR / f"factsheet-{year}.md").read_text(),
             (OUT_DIR / f"youtube-factsheet-{year}.md").read_text(),
             (OUT_DIR / f"pypi-factsheet-{year}.md").read_text()]
    return (f"# MLflow Wrapped {year} -- combined fact sheet\n\n"
            "Read all three parts and sign off before rendering. Numbers are "
            "pulled, framing is yours.\n\n---\n\n" + "\n\n---\n\n".join(parts))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=dt.date.today().year)
    args = ap.parse_args()

    payload = build(args.year)
    VIDEO_PUBLIC.mkdir(parents=True, exist_ok=True)
    out = VIDEO_PUBLIC / f"wrapped-{args.year}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / f"wrapped-factsheet-{args.year}.md").write_text(factsheet_bundle(args.year))

    print(f"wrote {out.relative_to(HERE.parent)}")
    print(f"wrote stats/out/wrapped-factsheet-{args.year}.md")
    print("\nHeadline numbers the video will show:")
    c, v = payload["code"], payload["video"]
    print(f"  {c['merged_prs']:,} PRs merged, {c['yoy_growth_pct']}% up on "
          f"{args.year - 1}'s {c['merged_prs_prior_year']:,}")
    print(f"  {c['authors']} authors, {c['first_timers']} of them brand new")
    print(f"  {c['releases']} stable releases, {c['release_first']} to {c['release_last']}")
    print(f"  {v['published']} videos, {v['views']:,} views, {v['minutes']:,} minutes")
    d = payload["downloads"]
    print(f"  {d['this_year']:,} downloads of `{d['package']}` "
          f"(+{d['yoy_growth_pct']}%), {d['all_time']:,} all time")
    print(f"  uv is {d['uv_share_pct']}% of pip-or-uv installs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
