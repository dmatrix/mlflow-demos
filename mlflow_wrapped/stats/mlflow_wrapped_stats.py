#!/usr/bin/env python3
"""Pull a year of mlflow/mlflow activity from the GitHub API and emit a stats JSON.

Everything here comes from public GitHub data, fetched through the `gh` CLI so that
authentication is handled by your existing `gh auth login` session -- no tokens are
read, minted or passed by this script.

Usage:
    python3 mlflow_wrapped_stats.py                     # current year
    python3 mlflow_wrapped_stats.py --year 2026
    python3 mlflow_wrapped_stats.py --year 2026 --stars  # also page star history (slow)
    python3 mlflow_wrapped_stats.py --no-cache           # ignore cached raw pulls

Output:
    out/stats-<year>.json   machine-readable, consumed by the Remotion video
    out/factsheet-<year>.md human-readable, for verification before you publish

Stdlib only. Requires the `gh` CLI on PATH.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import pathlib
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict

REPO = "mlflow/mlflow"
HERE = pathlib.Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache" / "v2"
OUT_DIR = HERE / "out"

# Logins that look human but are not. GitHub only suffixes *some* app logins with
# "[bot]" -- mlflow/mlflow has review apps like `mlflow-review` and `nailaopus` that
# carry no suffix and 404 on /users/<login>. So the real filter is the GraphQL
# __typename on the actor ("User" vs "Bot"); this list is a belt-and-braces backup
# for app accounts that GraphQL still reports as User.
EXTRA_BOT_LOGINS = {
    "mlflow-review",
    "nailaopus",
    "copilot-pull-request-reviewer",
    "copilot-swe-agent",
    "github-actions",
    "mlflow-app",
    "dependabot",
    "dependabot-preview",
    "renovate",
    "pre-commit-ci",
    "codecov",
}


def actor_login(actor: dict | None) -> str | None:
    """Login of a GraphQL actor, or None if it is absent or not a human account."""
    if not actor:
        return None
    login = actor.get("login")
    if not login:
        return None
    if actor.get("__typename") not in (None, "User"):
        return None
    low = login.lower()
    if low.endswith("[bot]") or low.removesuffix("[bot]") in EXTRA_BOT_LOGINS:
        return None
    return login


# GitHub answers an over-budget GraphQL query with a 5xx rather than an error body,
# and secondary rate limits surface the same way. Both clear on their own.
RETRYABLE = ("HTTP 502", "HTTP 503", "HTTP 504", "secondary rate limit",
             "timeout", "was submitted too quickly")


def gh(args: list[str], jq: str | None = None, tries: int = 5) -> object:
    """Run a gh command and parse its JSON stdout, retrying transient failures."""
    cmd = ["gh", *args]
    if jq:
        cmd += ["--jq", jq]
    for attempt in range(tries):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            break
        err = proc.stderr.strip()
        if attempt < tries - 1 and any(sig in err for sig in RETRYABLE):
            wait = 2 ** attempt * 3
            print(f"    transient ({err.splitlines()[-1][:60]}), retrying in {wait}s")
            time.sleep(wait)
            continue
        raise RuntimeError(f"gh failed: {' '.join(cmd[:4])}...\n{err}")
    out = proc.stdout.strip()
    if not out:
        return None
    if jq:
        # --jq streams one JSON value per line
        lines = [json.loads(line) for line in out.splitlines() if line.strip()]
        return lines[0] if len(lines) == 1 else lines
    return json.loads(out)


# --------------------------------------------------------------------------- #
# Pull: merged pull requests
# --------------------------------------------------------------------------- #

PR_QUERY = """
query($q: String!, $after: String) {
  search(query: $q, type: ISSUE, first: 50, after: $after) {
    issueCount
    pageInfo { hasNextPage endCursor }
    nodes {
      ... on PullRequest {
        number
        title
        url
        mergedAt
        additions
        deletions
        changedFiles
        author { login __typename }
        mergedBy { login __typename }
        reviews(first: 15) { nodes { author { login __typename } state } }
      }
    }
  }
}
"""


def search_prs(window_q: str) -> list[dict]:
    """Page through one search window, splitting it if it exceeds the 1000-result cap."""
    nodes: list[dict] = []
    after = None
    while True:
        args = ["api", "graphql", "-f", f"query={PR_QUERY}", "-f", f"q={window_q}"]
        if after:
            args += ["-f", f"after={after}"]
        data = gh(args)
        search = data["data"]["search"]
        nodes.extend(n for n in search["nodes"] if n)
        if search["issueCount"] > 1000 and after is None:
            raise WindowTooBig(search["issueCount"])
        if not search["pageInfo"]["hasNextPage"] or len(nodes) >= 1000:
            return nodes
        after = search["pageInfo"]["endCursor"]


class WindowTooBig(Exception):
    def __init__(self, count: int):
        super().__init__(f"window has {count} results, over the 1000 search cap")
        self.count = count


def date_windows(year: int, through: dt.date) -> list[tuple[str, str]]:
    """Monthly [start, end] windows covering `year` up to and including `through`."""
    windows = []
    for month in range(1, 13):
        start = dt.date(year, month, 1)
        if start > through:
            break
        last = dt.date(year, month, calendar.monthrange(year, month)[1])
        windows.append((start.isoformat(), min(last, through).isoformat()))
    return windows


def split_window(lo: str, hi: str) -> list[tuple[str, str]]:
    a, b = dt.date.fromisoformat(lo), dt.date.fromisoformat(hi)
    if a >= b:
        raise RuntimeError(f"cannot split single-day window {lo}, which is over the cap")
    mid = a + (b - a) / 2
    return [(a.isoformat(), mid.isoformat()),
            ((mid + dt.timedelta(days=1)).isoformat(), b.isoformat())]


def fetch_merged_prs(year: int, through: dt.date, use_cache: bool) -> list[dict]:
    cache = CACHE_DIR / f"prs-{year}.json"
    if use_cache and cache.exists():
        print(f"  (cached) {cache.relative_to(HERE)}")
        return json.loads(cache.read_text())

    prs: list[dict] = []
    queue = date_windows(year, through)
    while queue:
        lo, hi = queue.pop(0)
        q = f"repo:{REPO} is:pr is:merged merged:{lo}..{hi}"
        try:
            got = search_prs(q)
        except WindowTooBig as exc:
            print(f"  {lo}..{hi}: {exc.count} results, splitting")
            queue = split_window(lo, hi) + queue
            continue
        print(f"  {lo}..{hi}: {len(got)} PRs")
        prs.extend(got)

    # Search windows are inclusive on both ends; de-dupe defensively.
    unique = {p["number"]: p for p in prs}
    prs = sorted(unique.values(), key=lambda p: p["number"])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(prs, indent=1))
    return prs


# --------------------------------------------------------------------------- #
# Pull: first-time contributors
# --------------------------------------------------------------------------- #

def fetch_first_timers(logins: list[str], year: int, use_cache: bool) -> list[str]:
    """Authors whose first merged PR in the repo landed in `year`.

    Batches aliased search queries -- one alias per author -- to keep this to a few
    dozen requests instead of one per author.
    """
    cache = CACHE_DIR / f"first-timers-{year}.json"
    if use_cache and cache.exists():
        print(f"  (cached) {cache.relative_to(HERE)}")
        return json.loads(cache.read_text())

    first_timers: list[str] = []
    batch_size = 25
    for i in range(0, len(logins), batch_size):
        batch = logins[i:i + batch_size]
        parts = []
        for j, login in enumerate(batch):
            q = f'repo:{REPO} is:pr is:merged author:{login} merged:<{year}-01-01'
            parts.append(f'  a{j}: search(query: "{q}", type: ISSUE, first: 0) {{ issueCount }}')
        query = "query {\n" + "\n".join(parts) + "\n}"
        data = gh(["api", "graphql", "-f", f"query={query}"])
        for j, login in enumerate(batch):
            if data["data"][f"a{j}"]["issueCount"] == 0:
                first_timers.append(login)
        print(f"  checked {min(i + batch_size, len(logins))}/{len(logins)} authors")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(first_timers, indent=1))
    return first_timers


# --------------------------------------------------------------------------- #
# Pull: commits (for authored-at-local-time stats)
# --------------------------------------------------------------------------- #

def fetch_commits(year: int, through: dt.date, use_cache: bool) -> list[dict]:
    """Default-branch commits in `year`.

    Uses REST rather than GraphQL on purpose: REST preserves the author's original
    UTC offset in commit.author.date, which is what makes "written at 1am" mean 1am
    where the person actually was. GraphQL normalises to UTC and loses that.
    """
    cache = CACHE_DIR / f"commits-{year}.json"
    if use_cache and cache.exists():
        print(f"  (cached) {cache.relative_to(HERE)}")
        return json.loads(cache.read_text())

    rows = gh(
        ["api", f"repos/{REPO}/commits?since={year}-01-01T00:00:00Z"
                f"&until={through.isoformat()}T23:59:59Z&per_page=100", "--paginate"],
        jq=".[] | {date: .commit.author.date, login: (.author.login // null)}",
    )
    rows = rows if isinstance(rows, list) else [rows]
    print(f"  {len(rows)} commits on the default branch")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows, indent=1))
    return rows


LOCAL_TS = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})")


def local_hour(ts: str) -> int | None:
    """Hour-of-day in the author's own timezone, straight off the stored offset."""
    m = LOCAL_TS.match(ts or "")
    return int(m.group(4)) if m else None


# --------------------------------------------------------------------------- #
# Pull: releases
# --------------------------------------------------------------------------- #

def fetch_releases(year: int, use_cache: bool) -> list[dict]:
    cache = CACHE_DIR / f"releases-{year}.json"
    if use_cache and cache.exists():
        print(f"  (cached) {cache.relative_to(HERE)}")
        return json.loads(cache.read_text())

    rows = gh(
        ["api", f"repos/{REPO}/releases?per_page=100", "--paginate"],
        jq=".[] | {tag: .tag_name, published: .published_at, prerelease: .prerelease}",
    )
    rows = rows if isinstance(rows, list) else [rows]
    rows = [r for r in rows if (r["published"] or "").startswith(str(year))]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows, indent=1))
    return rows


def is_stable_mlflow_release(tag: str) -> bool:
    """A plain vX.Y.Z on the main Python package -- no rc, no sub-package prefix."""
    return bool(re.fullmatch(r"v\d+\.\d+\.\d+", tag))


# --------------------------------------------------------------------------- #
# Pull: star history (optional, slow)
# --------------------------------------------------------------------------- #

def fetch_stars_gained(year: int, use_cache: bool) -> int | None:
    cache = CACHE_DIR / f"stars-{year}.json"
    if use_cache and cache.exists():
        print(f"  (cached) {cache.relative_to(HERE)}")
        return json.loads(cache.read_text())

    print("  paging full star history, this takes a few minutes")
    rows = gh(
        ["api", f"repos/{REPO}/stargazers?per_page=100", "--paginate",
         "-H", "Accept: application/vnd.github.star+json"],
        jq=".[] | .starred_at",
    )
    rows = rows if isinstance(rows, list) else [rows]
    gained = sum(1 for r in rows if (r or "").startswith(str(year)))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(gained))
    return gained


# --------------------------------------------------------------------------- #
# Aggregate
# --------------------------------------------------------------------------- #

def pr_count(year_from: str, year_to: str) -> int:
    data = gh(["api", "-X", "GET", "search/issues",
               "-f", f"q=repo:{REPO} is:pr is:merged merged:{year_from}..{year_to}",
               "-F", "per_page=1"], jq=".total_count")
    return int(data)


def build_stats(year: int, through: dt.date, use_cache: bool, want_stars: bool) -> dict:
    print(f"\n[1/5] merged PRs in {year}")
    prs = fetch_merged_prs(year, through, use_cache)

    print(f"\n[2/5] prior-year comparison")
    prev_to = dt.date(year - 1, through.month, through.day).isoformat()
    prev = pr_count(f"{year - 1}-01-01", prev_to)
    print(f"  {year - 1} through {prev_to}: {prev} PRs")

    authors = Counter()
    mergers = Counter()
    reviewers = Counter()
    approvals = Counter()
    by_month = defaultdict(int)

    for p in prs:
        login = actor_login(p.get("author"))
        if login:
            authors[login] += 1
        merged_by = actor_login(p.get("mergedBy"))
        if merged_by:
            mergers[merged_by] += 1
        seen_reviewers = set()
        for r in (p.get("reviews") or {}).get("nodes") or []:
            rlogin = actor_login(r.get("author"))
            if not rlogin or rlogin == login:
                continue
            seen_reviewers.add(rlogin)
            if r.get("state") == "APPROVED":
                approvals[rlogin] += 1
        reviewers.update(seen_reviewers)
        if p.get("mergedAt"):
            by_month[p["mergedAt"][:7]] += 1

    print(f"\n[3/5] first-time contributors ({len(authors)} distinct authors to check)")
    first_timers = fetch_first_timers(sorted(authors), year, use_cache)

    print(f"\n[4/5] commits")
    commits = fetch_commits(year, through, use_cache)
    hours = Counter()
    for c in commits:
        h = local_hour(c.get("date"))
        if h is not None:
            hours[h] += 1
    midnight_hour = hours.get(0, 0)
    small_hours = sum(hours.get(h, 0) for h in (0, 1, 2, 3, 4))

    print(f"\n[5/5] releases")
    releases = fetch_releases(year, use_cache)
    # Order by publish date, not by tag string. Alphabetical sorting puts the
    # v2.11.5 backport first and v3.9.0 last, which would make the "first to last
    # release" range in the video flatly wrong.
    stable_rows = sorted((r for r in releases if is_stable_mlflow_release(r["tag"])),
                         key=lambda r: r["published"])
    stable = [r["tag"] for r in stable_rows]

    def pr_brief(p: dict) -> dict:
        return {
            "number": p["number"],
            "title": p["title"],
            "url": p["url"],
            "additions": p.get("additions"),
            "deletions": p.get("deletions"),
            "author": (p.get("author") or {}).get("login"),
        }

    top_removals = [pr_brief(p) for p in
                    sorted(prs, key=lambda p: -(p.get("deletions") or 0))[:5]]
    top_additions = [pr_brief(p) for p in
                     sorted(prs, key=lambda p: -(p.get("additions") or 0))[:5]]

    total_additions = sum(p.get("additions") or 0 for p in prs)
    total_deletions = sum(p.get("deletions") or 0 for p in prs)

    stars_gained = fetch_stars_gained(year, use_cache) if want_stars else None
    repo_now = gh(["api", f"repos/{REPO}"],
                  jq="{stars: .stargazers_count, forks: .forks_count}")

    def top(counter: Counter, n: int = 10) -> list[dict]:
        return [{"login": k, "count": v} for k, v in counter.most_common(n)]

    return {
        "meta": {
            "repo": REPO,
            "year": year,
            "window": {"from": f"{year}-01-01", "through": through.isoformat()},
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "source": "GitHub REST + GraphQL API via the gh CLI",
            "caveats": [
                "PR counts cover merged PRs only, bots included in the total but "
                "excluded from every per-person list.",
                "Reviewer counts credit one review per PR per person; self-reviews "
                "and bot reviews are dropped.",
                "Commit-hour stats use the author's own UTC offset as recorded in "
                "the commit, not a single normalised timezone.",
                "new_maintainers is NOT derivable from the public API -- fill it in "
                "by hand from the MLflow maintainers list and governance announcements.",
            ],
        },
        "headline": {
            "merged_prs": len(prs),
            "merged_prs_including_window_total": pr_count(f"{year}-01-01", through.isoformat()),
            "merged_prs_prior_year_same_window": prev,
            "yoy_growth_pct": round((len(prs) - prev) / prev * 100) if prev else None,
            "distinct_human_authors": len(authors),
            "first_time_contributors": len(first_timers),
            "stable_releases": len(stable),
            "lines_added": total_additions,
            "lines_removed": total_deletions,
        },
        "people": {
            "top_authors": top(authors),
            "top_mergers": top(mergers),
            "top_reviewers": top(reviewers),
            "top_approvers": top(approvals),
            "first_time_contributors": sorted(first_timers),
            "new_maintainers": [],
        },
        "releases": {
            "stable": stable,
            "all_tags": sorted(r["tag"] for r in releases),
        },
        "notable_prs": {
            "biggest_removals": top_removals,
            "biggest_additions": top_additions,
        },
        "rhythm": {
            "prs_by_month": dict(sorted(by_month.items())),
            "commits_by_local_hour": {str(h): hours.get(h, 0) for h in range(24)},
            "commits_in_midnight_hour": midnight_hour,
            "commits_between_midnight_and_5am": small_hours,
            "busiest_month": max(by_month, key=by_month.get) if by_month else None,
        },
        "repo_today": {
            "stars": repo_now["stars"],
            "forks": repo_now["forks"],
            "stars_gained_this_year": stars_gained,
        },
    }


# --------------------------------------------------------------------------- #
# Fact sheet
# --------------------------------------------------------------------------- #

def factsheet(s: dict) -> str:
    h, p, r = s["headline"], s["people"], s["rhythm"]
    s_notable_removals = s["notable_prs"]["biggest_removals"]
    s_notable_additions = s["notable_prs"]["biggest_additions"]
    y = s["meta"]["year"]
    lines = [
        f"# MLflow Wrapped {y} -- fact sheet",
        "",
        f"Repo: `{s['meta']['repo']}`  ",
        f"Window: {s['meta']['window']['from']} through {s['meta']['window']['through']}  ",
        f"Generated: {s['meta']['generated_at']}",
        "",
        "**Verify every number and every name below before this goes in a video.**",
        "",
        "## Headline",
        "",
        "| Stat | Value |",
        "|---|---|",
        f"| Merged PRs | {h['merged_prs']:,} |",
        f"| Merged PRs, {y - 1} same window | {h['merged_prs_prior_year_same_window']:,} |",
        f"| YoY growth | {h['yoy_growth_pct']}% |",
        f"| Distinct human authors | {h['distinct_human_authors']:,} |",
        f"| First-time contributors | {h['first_time_contributors']:,} |",
        f"| Stable releases | {h['stable_releases']} |",
        f"| Lines added | {h['lines_added']:,} |",
        f"| Lines removed | {h['lines_removed']:,} |",
        f"| Commits in the midnight hour | {r['commits_in_midnight_hour']:,} |",
        f"| Commits between midnight and 5am | {r['commits_between_midnight_and_5am']:,} |",
        f"| Busiest month | {r['busiest_month']} |",
        f"| Stars today | {s['repo_today']['stars']:,} |",
        "",
        "## Releases",
        "",
        "Stable, in release order: " + ", ".join(s["releases"]["stable"]),
        "",
        "## Shoutout candidates",
        "",
    ]
    for label, key in [("Most PRs authored", "top_authors"),
                       ("Most PRs merged", "top_mergers"),
                       ("Most PRs reviewed", "top_reviewers"),
                       ("Most approvals given", "top_approvers")]:
        lines.append(f"**{label}**")
        lines.append("")
        for row in p[key][:10]:
            lines.append(f"- `{row['login']}` -- {row['count']:,}")
        lines.append("")

    lines += [
        "## Notable PRs",
        "",
        "Pick one that tells a story -- the raw maxima are usually vendoring or "
        "backport churn, not a human achievement.",
        "",
        "**Biggest removals**",
        "",
    ]
    for row in s_notable_removals:
        lines.append(f"- [#{row['number']}]({row['url']}) -- -{row['deletions']:,} lines "
                     f"-- {row['title']} (`{row['author']}`)")
    lines += ["", "**Biggest additions**", ""]
    for row in s_notable_additions:
        lines.append(f"- [#{row['number']}]({row['url']}) -- +{row['additions']:,} lines "
                     f"-- {row['title']} (`{row['author']}`)")
    lines += [
        "",
        "## First-time contributors",
        "",
        f"{h['first_time_contributors']} people landed their first MLflow PR in {y}:",
        "",
        ", ".join(f"`{x}`" for x in p["first_time_contributors"]) or "_none found_",
        "",
        "## Caveats",
        "",
    ]
    lines += [f"- {c}" for c in s["meta"]["caveats"]]
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=dt.date.today().year)
    ap.add_argument("--through", help="last day to include (YYYY-MM-DD), default today")
    ap.add_argument("--stars", action="store_true", help="also page star history (slow)")
    ap.add_argument("--no-cache", action="store_true", help="ignore cached raw pulls")
    args = ap.parse_args()

    through = dt.date.fromisoformat(args.through) if args.through else dt.date.today()
    if through.year != args.year:
        through = dt.date(args.year, 12, 31)

    try:
        subprocess.run(["gh", "auth", "status"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("error: the gh CLI must be installed and logged in (`gh auth login`)",
              file=sys.stderr)
        return 1

    stats = build_stats(args.year, through, not args.no_cache, args.stars)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"stats-{args.year}.json"
    md_path = OUT_DIR / f"factsheet-{args.year}.md"
    json_path.write_text(json.dumps(stats, indent=2) + "\n")
    md_path.write_text(factsheet(stats))

    print(f"\nwrote {json_path.relative_to(HERE)}")
    print(f"wrote {md_path.relative_to(HERE)}")
    print("\nReview the fact sheet before using any of it. Names especially.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
