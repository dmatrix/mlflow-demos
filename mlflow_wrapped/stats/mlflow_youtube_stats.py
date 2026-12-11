#!/usr/bin/env python3
"""Pull a year of MLflow YouTube activity -- webinars, series, ambassadors, meetups.

Reads the public channel pages (no API key, no login). For every playlist on
youtube.com/@mlflowoss/playlists, plus the channel's videos / streams / shorts tabs,
it collects each video's exact upload date, view count and duration, then buckets
them by year and by programme.

Only public data is read, and no identifying information is sent: requests carry a
generic browser user agent and nothing else.

Usage:
    python3 mlflow_youtube_stats.py                      # current year
    python3 mlflow_youtube_stats.py --year 2026
    python3 mlflow_youtube_stats.py --no-cache           # refetch every video page

Output:
    out/youtube-<year>.json
    out/youtube-factsheet-<year>.md

Stdlib only. Scrapes undocumented page structure, so it is inherently brittle -- if
counts come back zero, YouTube changed its markup and the regexes below need a look.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

CHANNEL = "@mlflowoss"
HERE = pathlib.Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache" / "youtube"
OUT_DIR = HERE / "out"

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36")

# Programme buckets. Matched against the playlist title, first hit wins, so order
# matters: "MLflow Community Meetups" must be tested before the generic series rules.
PROGRAMME_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("ambassadors", ("ambassador",)),
    ("webinars", ("webinar",)),
    ("meetups", ("meetup", "community meeting")),
    ("podcasts", ("podcast",)),
    ("conferences", ("conference", "summit", "event")),
    ("shorts", ("short",)),
    ("tutorials_and_series", ("tutorial", "series", "getting started", "a-z",
                              "mastering", "course", "workshop")),
]

VIDEO_ID = re.compile(r'"videoId":"([A-Za-z0-9_-]{11})"')
PLAYLIST_ID = re.compile(r'"(?:playlistId|contentId)":"(PL[A-Za-z0-9_-]{10,})"')
INITIAL_DATA = re.compile(r"var ytInitialData = (\{.*?\});</script>", re.S)
UPLOAD_DATE = re.compile(r'"uploadDate":"([0-9]{4}-[0-9]{2}-[0-9]{2})')
VIEW_COUNT = re.compile(r'"viewCount":"([0-9]+)"')
LENGTH_SECONDS = re.compile(r'"lengthSeconds":"([0-9]+)"')
VIDEO_TITLE = re.compile(r'"title":\{"simpleText":"(.*?)"\}')
OG_TITLE = re.compile(r'<meta property="og:title" content="(.*?)"')
SUBSCRIBERS = re.compile(r'"([0-9.,]+[KMB]?) subscribers"')


class RateLimited(RuntimeError):
    """YouTube is throttling this client.

    Raised rather than swallowed because the alternative is silent and dangerous:
    a throttled run used to return no upload dates, every video got dropped, and
    the fact sheet reported a confident "0 videos published" for a channel that
    had published all year. A hard failure is the only safe response -- rerun when
    the block clears, which usually takes minutes to a few hours.
    """


def fetch(url: str, tries: int = 3) -> str:
    """GET a page as text. Nothing about the caller is sent beyond a generic UA."""
    last: Exception | None = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                final = resp.geturl()
                # A throttled request is answered with a 302 to google.com/sorry,
                # which then 429s. Catch both shapes.
                if "/sorry/" in final or "google.com/sorry" in final:
                    raise RateLimited(f"throttled: {url} redirected to {final}")
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                raise RateLimited(f"throttled: HTTP 429 for {url}") from exc
            last = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
        if attempt < tries - 1:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}: {last}")


def unescape_json_str(raw: str) -> str:
    try:
        return json.loads(f'"{raw}"')
    except json.JSONDecodeError:
        return raw


def deep_find(obj: object, key: str):
    """Yield every value stored under `key`, at any depth."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                yield v
            yield from deep_find(v, key)
    elif isinstance(obj, list):
        for v in obj:
            yield from deep_find(v, key)


# --------------------------------------------------------------------------- #
# Playlists
# --------------------------------------------------------------------------- #

def programme_of(title: str) -> str:
    low = title.lower()
    for bucket, needles in PROGRAMME_RULES:
        if any(n in low for n in needles):
            return bucket
    return "other"


def fetch_playlists() -> list[dict]:
    """Playlist id, title and advertised video count from the channel's playlists tab."""
    html = fetch(f"https://www.youtube.com/{CHANNEL}/playlists")
    m = INITIAL_DATA.search(html)
    if not m:
        raise RuntimeError("no ytInitialData on the playlists page; markup changed")
    data = json.loads(m.group(1))

    playlists: dict[str, dict] = {}
    for lockup in deep_find(data, "lockupViewModel"):
        pid = lockup.get("contentId")
        if not isinstance(pid, str) or not pid.startswith("PL"):
            continue
        meta = lockup.get("metadata", {}).get("lockupMetadataViewModel", {})
        title = meta.get("title", {}).get("content")
        count = None
        thumb = (lockup.get("contentImage", {})
                 .get("collectionThumbnailViewModel", {})
                 .get("primaryThumbnail", {})
                 .get("thumbnailViewModel", {}))
        for overlay in thumb.get("overlays", []):
            badge = overlay.get("thumbnailOverlayBadgeViewModel", {})
            for b in badge.get("thumbnailBadges", []):
                text = b.get("thumbnailBadgeViewModel", {}).get("text", "")
                if "video" in text:
                    count = int(re.sub(r"[^0-9]", "", text) or 0)
        if title:
            playlists[pid] = {"playlist_id": pid, "title": title,
                              "advertised_video_count": count,
                              "programme": programme_of(title)}
    return sorted(playlists.values(), key=lambda p: p["title"])


def fetch_playlist_video_ids(pid: str) -> list[str]:
    """Video ids in a playlist, in order, de-duplicated.

    Only the first page is read. YouTube serves 100 items per page; every MLflow
    playlist is well under that today, but a playlist that grows past 100 would be
    silently truncated -- the advertised_video_count mismatch check catches it.
    """
    html = fetch(f"https://www.youtube.com/playlist?list={pid}")
    seen, ordered = set(), []
    for vid in VIDEO_ID.findall(html):
        if vid not in seen:
            seen.add(vid)
            ordered.append(vid)
    return ordered


def fetch_channel_tab_video_ids(tab: str) -> list[str]:
    """Video ids from a channel tab (videos / streams / shorts), first page only."""
    try:
        html = fetch(f"https://www.youtube.com/{CHANNEL}/{tab}")
    except RuntimeError:
        return []
    seen, ordered = set(), []
    for vid in VIDEO_ID.findall(html):
        if vid not in seen:
            seen.add(vid)
            ordered.append(vid)
    return ordered


def fetch_subscribers() -> str | None:
    html = fetch(f"https://www.youtube.com/{CHANNEL}")
    m = SUBSCRIBERS.search(html)
    return m.group(1) if m else None


# --------------------------------------------------------------------------- #
# Videos
# --------------------------------------------------------------------------- #

def video_meta(vid: str, use_cache: bool) -> dict | None:
    cache = CACHE_DIR / f"{vid}.json"
    if use_cache and cache.exists():
        try:
            return json.loads(cache.read_text())
        except json.JSONDecodeError:
            pass
    # A RateLimited here must propagate: see the class docstring.
    html = fetch(f"https://www.youtube.com/watch?v={vid}")

    date = UPLOAD_DATE.search(html)
    views = VIEW_COUNT.search(html)
    length = LENGTH_SECONDS.search(html)
    title = VIDEO_TITLE.search(html) or OG_TITLE.search(html)
    if not date:
        return None
    meta = {
        "video_id": vid,
        "title": unescape_json_str(title.group(1)) if title else None,
        "upload_date": date.group(1),
        "views": int(views.group(1)) if views else None,
        "duration_seconds": int(length.group(1)) if length else None,
        "url": f"https://www.youtube.com/watch?v={vid}",
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(meta, indent=1))
    return meta


# Share of video pages that may fail to parse before the run is treated as
# unreliable. A handful of private or region-blocked videos is normal; most of the
# channel failing means we are being throttled or the markup changed.
MAX_UNPARSEABLE_SHARE = 0.15


def fetch_all_videos(vids: list[str], use_cache: bool) -> dict[str, dict]:
    out: dict[str, dict] = {}
    done = 0
    unparseable: list[str] = []
    # 3 workers, not 6. Bulk-fetching a couple of hundred watch pages is what
    # trips YouTube's throttle in the first place.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for vid, meta in zip(vids, pool.map(lambda v: video_meta(v, use_cache), vids)):
            done += 1
            if meta:
                out[meta["video_id"]] = meta
            else:
                unparseable.append(vid)
            if done % 20 == 0 or done == len(vids):
                print(f"  {done}/{len(vids)} videos"
                      + (f", {len(unparseable)} unparseable" if unparseable else ""))

    if vids and len(unparseable) / len(vids) > MAX_UNPARSEABLE_SHARE:
        raise RuntimeError(
            f"{len(unparseable)} of {len(vids)} video pages yielded no upload date "
            f"({len(unparseable) / len(vids):.0%}, over the "
            f"{MAX_UNPARSEABLE_SHARE:.0%} threshold).\n"
            "Refusing to emit stats from this run: a previous version of this "
            "script would have reported '0 videos published' instead. Likely "
            "throttling (rerun later) or changed markup (check the regexes)."
        )
    if unparseable:
        print(f"  note: {len(unparseable)} videos had no parseable upload date, "
              "within tolerance -- usually private or removed")
    return out


# --------------------------------------------------------------------------- #
# Aggregate
# --------------------------------------------------------------------------- #

def build(year: int, use_cache: bool) -> dict:
    print("\n[1/4] playlists")
    playlists = fetch_playlists()
    for p in playlists:
        print(f"  {p['advertised_video_count']:>3} videos | {p['programme']:<20} "
              f"| {p['title']}")

    print("\n[2/4] playlist contents")
    members: dict[str, list[str]] = {}
    for p in playlists:
        ids = fetch_playlist_video_ids(p["playlist_id"])
        members[p["playlist_id"]] = ids
        p["resolved_video_count"] = len(ids)
        flag = "" if p["advertised_video_count"] in (None, len(ids)) else "  <-- MISMATCH"
        print(f"  {p['title']}: {len(ids)}{flag}")

    print("\n[3/4] channel tabs (catches videos in no playlist)")
    tab_ids: dict[str, list[str]] = {}
    for tab in ("videos", "streams", "shorts"):
        ids = fetch_channel_tab_video_ids(tab)
        tab_ids[tab] = ids
        print(f"  {tab}: {len(ids)}")

    all_ids = sorted({v for ids in members.values() for v in ids} |
                     {v for ids in tab_ids.values() for v in ids})
    print(f"\n[4/4] video metadata ({len(all_ids)} distinct videos)")
    videos = fetch_all_videos(all_ids, use_cache)

    # programme of a video = programme of the playlists it belongs to
    video_programmes: dict[str, set[str]] = defaultdict(set)
    video_playlists: dict[str, set[str]] = defaultdict(set)
    for p in playlists:
        for vid in members[p["playlist_id"]]:
            video_programmes[vid].add(p["programme"])
            video_playlists[vid].add(p["title"])

    in_year = {v: m for v, m in videos.items() if m["upload_date"].startswith(str(year))}

    by_programme: dict[str, dict] = {}
    for bucket, _ in PROGRAMME_RULES + [("other", ())]:
        in_bucket = lambda v: bucket in video_programmes.get(v, set())  # noqa: E731
        picked = [m for v, m in in_year.items() if in_bucket(v)]
        lifetime = [m for v, m in videos.items() if in_bucket(v)]
        if not lifetime and bucket == "other":
            continue
        by_programme[bucket] = {
            "videos_this_year": len(picked),
            "views_this_year": sum(m["views"] or 0 for m in picked),
            "minutes_this_year": round(sum(m["duration_seconds"] or 0 for m in picked) / 60),
            # All-time matters for programmes that predate the year: the Ambassadors
            # playlist is 19 videos deep but only some landed this year.
            "videos_all_time": len(lifetime),
            "views_all_time": sum(m["views"] or 0 for m in lifetime),
            "titles": [m["title"] for m in
                       sorted(picked, key=lambda m: m["upload_date"])],
            "titles_all_time": [m["title"] for m in
                                sorted(lifetime, key=lambda m: m["upload_date"])],
        }

    unfiled = [m for v, m in in_year.items() if v not in video_programmes]
    by_month = Counter(m["upload_date"][:7] for m in in_year.values())
    top_viewed = sorted(in_year.values(), key=lambda m: -(m["views"] or 0))[:10]
    longest = sorted(in_year.values(), key=lambda m: -(m["duration_seconds"] or 0))[:5]

    return {
        "meta": {
            "channel": f"https://www.youtube.com/{CHANNEL}",
            "year": year,
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "source": "public YouTube channel and playlist pages, scraped without an API key",
            "caveats": [
                "View counts are as of the generated_at timestamp, not end-of-year.",
                "A video counted under a programme is a video in that playlist; a video "
                "in two playlists counts in both, so programme totals overlap and must "
                "not be summed.",
                "Only the first page of each playlist and channel tab is read (100 items). "
                "Watch the MISMATCH flags in the run log.",
                "Scraped from undocumented markup. Re-verify before publishing.",
            ],
        },
        "channel": {
            "subscribers_label": fetch_subscribers(),
            "playlists": playlists,
            "videos_known_total": len(videos),
        },
        "headline": {
            "videos_published": len(in_year),
            "total_views_of_this_years_videos": sum(m["views"] or 0 for m in in_year.values()),
            "total_minutes_published": round(
                sum(m["duration_seconds"] or 0 for m in in_year.values()) / 60),
            "ambassador_videos": by_programme.get("ambassadors", {}).get("videos_this_year", 0),
            "ambassador_videos_all_time": by_programme.get("ambassadors", {}).get("videos_all_time", 0),
            "webinars": by_programme.get("webinars", {}).get("videos_this_year", 0),
            "webinars_all_time": by_programme.get("webinars", {}).get("videos_all_time", 0),
            "community_meetups": by_programme.get("meetups", {}).get("videos_this_year", 0),
            "community_meetups_all_time": by_programme.get("meetups", {}).get("videos_all_time", 0),
        },
        "by_programme": by_programme,
        "rhythm": {
            "videos_by_month": dict(sorted(by_month.items())),
            "busiest_month": by_month.most_common(1)[0][0] if by_month else None,
        },
        "top_viewed": [{"title": m["title"], "views": m["views"], "url": m["url"],
                        "upload_date": m["upload_date"],
                        "playlists": sorted(video_playlists.get(m["video_id"], []))}
                       for m in top_viewed],
        "longest": [{"title": m["title"], "minutes": round((m["duration_seconds"] or 0) / 60),
                     "url": m["url"]} for m in longest],
        "unfiled_this_year": [{"title": m["title"], "url": m["url"],
                               "upload_date": m["upload_date"]} for m in unfiled],
    }


def factsheet(s: dict) -> str:
    h, y = s["headline"], s["meta"]["year"]
    lines = [
        f"# MLflow on YouTube, {y} -- fact sheet",
        "",
        f"Channel: {s['meta']['channel']}  ",
        f"Subscribers: {s['channel']['subscribers_label'] or 'unknown'}  ",
        f"Generated: {s['meta']['generated_at']}",
        "",
        "## Headline",
        "",
        "| Stat | Value |",
        "|---|---|",
        f"| Videos published in {y} | {h['videos_published']} |",
        f"| Views on those videos (today) | {h['total_views_of_this_years_videos']:,} |",
        f"| Minutes published | {h['total_minutes_published']:,} |",
        f"| Ambassador videos | {h['ambassador_videos']} "
        f"(all time: {h['ambassador_videos_all_time']}) |",
        f"| Webinars | {h['webinars']} (all time: {h['webinars_all_time']}) |",
        f"| Community meetups | {h['community_meetups']} "
        f"(all time: {h['community_meetups_all_time']}) |",
        f"| Busiest month | {s['rhythm']['busiest_month']} |",
        "",
        "## By programme",
        "",
        "Counts overlap where a video sits in more than one playlist. Do not sum them.",
        "",
        "| Programme | Videos | Views | Minutes | Videos all time | Views all time |",
        "|---|---|---|---|---|---|",
    ]
    for bucket, d in s["by_programme"].items():
        lines.append(f"| {bucket} | {d['videos_this_year']} | "
                     f"{d['views_this_year']:,} | {d['minutes_this_year']:,} | "
                     f"{d['videos_all_time']} | {d['views_all_time']:,} |")

    lines += ["", "## All playlists on the channel", "",
              "| Playlist | Programme | Advertised | Resolved |", "|---|---|---|---|"]
    for p in s["channel"]["playlists"]:
        lines.append(f"| {p['title']} | {p['programme']} | "
                     f"{p['advertised_video_count']} | {p['resolved_video_count']} |")

    lines += ["", f"## Most-viewed {y} videos", ""]
    for v in s["top_viewed"]:
        lines.append(f"- [{v['title']}]({v['url']}) -- {v['views']:,} views "
                     f"({v['upload_date']})")

    if s["by_programme"].get("ambassadors"):
        lines += ["", f"## Ambassador videos in {y}", ""]
        for t in s["by_programme"]["ambassadors"]["titles"]:
            lines.append(f"- {t}")

    if s["by_programme"].get("webinars"):
        lines += ["", f"## Webinars in {y}", ""]
        for t in s["by_programme"]["webinars"]["titles"]:
            lines.append(f"- {t}")

    if s["unfiled_this_year"]:
        lines += ["", "## In no playlist (check these are meant to be uncategorised)", ""]
        for v in s["unfiled_this_year"]:
            lines.append(f"- [{v['title']}]({v['url']}) ({v['upload_date']})")

    lines += ["", "## Caveats", ""] + [f"- {c}" for c in s["meta"]["caveats"]] + [""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=dt.date.today().year)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    try:
        stats = build(args.year, not args.no_cache)
    except RateLimited as exc:
        print(
            f"\nerror: {exc}\n\n"
            "YouTube is throttling this client. This happens after a few hundred\n"
            "watch-page fetches and usually clears in minutes to a few hours.\n\n"
            "Nothing was written. Rerun `python3 mlflow_youtube_stats.py --year "
            f"{args.year}` later; cached videos are reused, so a retry only\n"
            "fetches what is still missing.",
            file=sys.stderr,
        )
        return 2

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"youtube-{args.year}.json").write_text(json.dumps(stats, indent=2) + "\n")
    (OUT_DIR / f"youtube-factsheet-{args.year}.md").write_text(factsheet(stats))
    print(f"\nwrote out/youtube-{args.year}.json")
    print(f"wrote out/youtube-factsheet-{args.year}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
