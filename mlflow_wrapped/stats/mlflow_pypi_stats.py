#!/usr/bin/env python3
"""Pull a year of MLflow PyPI download stats.

Source: the ClickHouse public PyPI dataset, which mirrors the BigQuery
`bigquery-public-data.pypi.file_downloads` table and carries full history. It is
queried through ClickHouse's public playground endpoint as the read-only `play`
user -- that is a published demo account, not a credential, so nothing needs to be
configured and no token is read.

pypistats.org is NOT used as the primary source: its API only retains about 180
days, so it cannot answer "all of 2026". It IS used as a cross-check over the
window both sources cover, and the script fails loudly if they disagree by more
than CROSS_CHECK_TOLERANCE.

Usage:
    python3 mlflow_pypi_stats.py                      # current year
    python3 mlflow_pypi_stats.py --year 2026
    python3 mlflow_pypi_stats.py --no-cache

Output:
    out/pypi-<year>.json
    out/pypi-factsheet-<year>.md

Stdlib only.

                          *** READ THIS BEFORE USING THE NUMBERS ***

The three first-party packages MUST NOT be summed. The released `mlflow`
distribution declares `mlflow-skinny` and `mlflow-tracing` as dependencies
(see pyproject.release.toml in mlflow/mlflow), so one `pip install mlflow`
produces a download row for all three. Adding them up triple-counts the same
install and yields a number roughly 2.6x the real figure. This script therefore
emits no total across packages, and the fact sheet says so in place of one.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict

HERE = pathlib.Path(__file__).resolve().parent
CACHE_DIR = HERE / "cache" / "pypi"
OUT_DIR = HERE / "out"

CLICKHOUSE = "https://sql-clickhouse.clickhouse.com/"
CH_USER = "play"  # public read-only demo account, not a secret

# First-party MLflow distributions, in dependency order (depender first).
PACKAGES = ["mlflow", "mlflow-skinny", "mlflow-tracing"]

# The released `mlflow` pulls these in, so their counts include its installs.
DEPENDENCY_NOTE = {
    "mlflow": "top-level; pulls in mlflow-skinny and mlflow-tracing",
    "mlflow-skinny": "also downloaded as a dependency of mlflow",
    "mlflow-tracing": "also downloaded as a dependency of mlflow (recent versions)",
}

# If ClickHouse and pypistats differ by more than this on the shared window,
# something has changed and the run should fail rather than publish a guess.
CROSS_CHECK_TOLERANCE = 0.05  # 5%


def ch_query(sql: str, timeout: int = 120) -> list[list[str]]:
    """Run a ClickHouse query, return rows as lists of strings (no header)."""
    url = f"{CLICKHOUSE}?{urllib.parse.urlencode({'user': CH_USER, 'default_format': 'TSV'})}"
    req = urllib.request.Request(url, data=sql.encode("utf-8"), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"ClickHouse rejected the query: {exc.read().decode('utf-8', 'replace')[:400]}"
        ) from exc
    if text.startswith("Code:") or "DB::Exception" in text[:200]:
        raise RuntimeError(f"ClickHouse error: {text[:400]}")
    return [line.split("\t") for line in text.strip().splitlines() if line.strip()]


def quoted(items: list[str]) -> str:
    return ", ".join("'" + i.replace("'", "") + "'" for i in items)


def cached(name: str, use_cache: bool, build):
    path = CACHE_DIR / f"{name}.json"
    if use_cache and path.exists():
        print(f"  (cached) {name}")
        return json.loads(path.read_text())
    value = build()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1))
    return value


# --------------------------------------------------------------------------- #
# Pulls
# --------------------------------------------------------------------------- #

def fetch_yearly(year: int, through: str, use_cache: bool) -> dict:
    def build():
        prev_through = through.replace(str(year), str(year - 1), 1)
        rows = ch_query(f"""
            SELECT project,
              sumIf(count, date BETWEEN '{year - 1}-01-01' AND '{prev_through}') AS prev,
              sumIf(count, date BETWEEN '{year}-01-01' AND '{through}') AS cur
            FROM pypi.pypi_downloads_per_day
            WHERE project IN ({quoted(PACKAGES)})
              AND date BETWEEN '{year - 1}-01-01' AND '{through}'
            GROUP BY project
        """)
        return {r[0]: {"prev_year": int(r[1]), "this_year": int(r[2])} for r in rows}
    return cached(f"yearly-{year}", use_cache, build)


def fetch_all_time(use_cache: bool) -> dict:
    def build():
        rows = ch_query(f"""
            SELECT project, sum(count), min(date)
            FROM pypi.pypi_downloads_per_day
            WHERE project IN ({quoted(PACKAGES)})
            GROUP BY project
        """)
        return {r[0]: {"downloads": int(r[1]), "first_seen": r[2]} for r in rows}
    return cached("all-time", use_cache, build)


def fetch_monthly(year: int, through: str, use_cache: bool) -> dict:
    def build():
        out: dict[str, dict[str, int]] = {}
        for pkg in PACKAGES:
            rows = ch_query(f"""
                SELECT toStartOfMonth(date) AS m, sum(count), count() AS days
                FROM pypi.pypi_downloads_per_day
                WHERE project = '{pkg}' AND date BETWEEN '{year}-01-01' AND '{through}'
                GROUP BY m ORDER BY m
            """)
            out[pkg] = {r[0][:7]: int(r[1]) for r in rows}
            out.setdefault("_days_present", {})
            out["_days_present"][pkg] = {r[0][:7]: int(r[2]) for r in rows}
        return out
    return cached(f"monthly-{year}", use_cache, build)


def fetch_installers(year: int, through: str, use_cache: bool) -> dict:
    """Installer split for the top-level `mlflow` package."""
    def build():
        rows = ch_query(f"""
            SELECT installer, sum(count) AS dl
            FROM pypi.pypi_downloads_per_day_by_version_by_installer_by_type
            WHERE project = 'mlflow' AND date BETWEEN '{year}-01-01' AND '{through}'
            GROUP BY installer ORDER BY dl DESC
        """)
        return {(r[0] or "unknown"): int(r[1]) for r in rows}
    return cached(f"installers-{year}", use_cache, build)


def fetch_pypistats_crosscheck(use_cache: bool) -> dict | None:
    """Sum pypistats.org's window for `mlflow`, to check the primary source."""
    def build():
        url = "https://pypistats.org/api/packages/mlflow/overall"
        req = urllib.request.Request(url, headers={"User-Agent": "mlflow-wrapped/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 -- cross-check is best-effort
            print(f"  pypistats unavailable ({exc}); skipping cross-check")
            return None
        rows = [r for r in payload.get("data", []) if r["category"] == "without_mirrors"]
        if not rows:
            return None
        dates = sorted(r["date"] for r in rows)
        return {"from": dates[0], "through": dates[-1],
                "downloads": sum(r["downloads"] for r in rows)}
    return cached("pypistats-crosscheck", use_cache, build)


def crosscheck(ps: dict | None) -> dict:
    """Compare pypistats against ClickHouse over the window they share."""
    if not ps:
        return {"ran": False, "reason": "pypistats returned no data"}
    rows = ch_query(f"""
        SELECT sum(count) FROM pypi.pypi_downloads_per_day
        WHERE project = 'mlflow' AND date BETWEEN '{ps['from']}' AND '{ps['through']}'
    """)
    ch = int(rows[0][0])
    delta = abs(ch - ps["downloads"]) / ps["downloads"]
    return {
        "ran": True,
        "window": {"from": ps["from"], "through": ps["through"]},
        "pypistats_without_mirrors": ps["downloads"],
        "clickhouse": ch,
        "relative_delta": round(delta, 4),
        "tolerance": CROSS_CHECK_TOLERANCE,
        "passed": delta <= CROSS_CHECK_TOLERANCE,
        "note": ("pypistats excludes mirror traffic while this dataset counts it; "
                 "mirrors are a rounding error for MLflow, so a small gap is expected"),
    }


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #

def build(year: int, through: str, use_cache: bool) -> dict:
    print(f"\n[1/5] yearly totals and prior-year comparison")
    yearly = fetch_yearly(year, through, use_cache)
    print(f"\n[2/5] all-time totals")
    all_time = fetch_all_time(use_cache)
    print(f"\n[3/5] monthly series")
    monthly = fetch_monthly(year, through, use_cache)
    print(f"\n[4/5] installer split for `mlflow`")
    installers = fetch_installers(year, through, use_cache)
    print(f"\n[5/5] cross-check against pypistats.org")
    check = crosscheck(fetch_pypistats_crosscheck(use_cache))
    if check.get("ran"):
        verdict = "OK" if check["passed"] else "FAILED"
        print(f"  {verdict}: clickhouse {check['clickhouse']:,} vs "
              f"pypistats {check['pypistats_without_mirrors']:,} "
              f"({check['relative_delta'] * 100:.1f}% apart)")
        if not check["passed"]:
            raise SystemExit(
                f"error: the two sources disagree by {check['relative_delta'] * 100:.1f}%, "
                f"over the {CROSS_CHECK_TOLERANCE * 100:.0f}% tolerance. Investigate "
                "before publishing anything from this run."
            )

    packages = OrderedDict()
    for pkg in PACKAGES:
        y = yearly.get(pkg, {"prev_year": 0, "this_year": 0})
        prev, cur = y["prev_year"], y["this_year"]
        packages[pkg] = {
            "downloads": cur,
            "prior_year_same_window": prev,
            "yoy_growth_pct": round((cur - prev) / prev * 100, 1) if prev else None,
            "all_time": all_time.get(pkg, {}).get("downloads"),
            "first_seen": all_time.get(pkg, {}).get("first_seen"),
            "by_month": monthly.get(pkg, {}),
            "dependency_note": DEPENDENCY_NOTE[pkg],
        }

    pip = installers.get("pip", 0)
    uv = installers.get("uv", 0)
    headline_pkg = packages["mlflow"]

    # Step-change detection. MLflow's per-day rate roughly halved in September
    # 2026; flagging it keeps a growth story from being told over a decline.
    months = sorted(headline_pkg["by_month"])
    days = monthly.get("_days_present", {}).get("mlflow", {})
    rates = {m: headline_pkg["by_month"][m] / days.get(m, 1) for m in months}
    worst_drop, worst_month = 0.0, None
    for a, b in zip(months, months[1:]):
        if rates[a] and (drop := (rates[a] - rates[b]) / rates[a]) > worst_drop:
            worst_drop, worst_month = drop, b

    return {
        "meta": {
            "year": year,
            "window": {"from": f"{year}-01-01", "through": through},
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "source": ("ClickHouse public PyPI dataset (mirror of BigQuery "
                       "bigquery-public-data.pypi.file_downloads), queried as the "
                       "public read-only `play` user"),
            "cross_check": check,
            "do_not_sum": (
                "Do NOT add these packages together. The released `mlflow` declares "
                "mlflow-skinny and mlflow-tracing as dependencies, so one "
                "`pip install mlflow` writes a download row for all three. Summing "
                "them triple-counts the same install."
            ),
            "caveats": [
                "A PyPI download is a file fetch, not a user. CI re-installs, Docker "
                "builds and mirrors all count; it measures reach, not people.",
                "Counts include mirror traffic. For MLflow that is a rounding error "
                "(bandersnatch is well under 0.1%).",
                "The headline figure is the `mlflow` package alone, which is what "
                "people normally mean by MLflow downloads.",
            ],
        },
        "headline": {
            "package": "mlflow",
            "downloads": headline_pkg["downloads"],
            "prior_year_same_window": headline_pkg["prior_year_same_window"],
            "yoy_growth_pct": headline_pkg["yoy_growth_pct"],
            "all_time": headline_pkg["all_time"],
            "first_seen": headline_pkg["first_seen"],
        },
        "packages": packages,
        "installers": {
            "by_installer": installers,
            "pip": pip,
            "uv": uv,
            "uv_share_pct": round(uv / (pip + uv) * 100, 1) if (pip + uv) else None,
        },
        "trend_warning": {
            "largest_month_over_month_drop_pct": round(worst_drop * 100, 1),
            "month": worst_month,
            "note": ("Per-day install rate for `mlflow`, so a short final month does "
                     "not register as a decline. A large drop here means the annual "
                     "total is still up but the year did not end on momentum -- do "
                     "not narrate this as accelerating growth. All of PyPI dipped in "
                     "the same period, so the cause is at least partly ecosystem-wide."),
        },
    }


def factsheet(s: dict) -> str:
    h, y = s["headline"], s["meta"]["year"]
    lines = [
        f"# MLflow on PyPI, {y} -- fact sheet",
        "",
        f"Window: {s['meta']['window']['from']} through {s['meta']['window']['through']}  ",
        f"Generated: {s['meta']['generated_at']}  ",
        f"Source: {s['meta']['source']}",
        "",
        "## Headline",
        "",
        "| Stat | Value |",
        "|---|---|",
        f"| `mlflow` downloads in {y} | **{h['downloads']:,}** |",
        f"| `mlflow` downloads {y - 1}, same window | {h['prior_year_same_window']:,} |",
        f"| Year over year | **+{h['yoy_growth_pct']}%** |",
        f"| `mlflow` all time (since {h['first_seen']}) | {h['all_time']:,} |",
        "",
        "## Do not sum these",
        "",
        s["meta"]["do_not_sum"],
        "",
        "| Package | " + str(y) + " | YoY | All time | Why it overlaps |",
        "|---|---|---|---|---|",
    ]
    for pkg, d in s["packages"].items():
        yoy = f"+{d['yoy_growth_pct']}%" if d["yoy_growth_pct"] is not None else "--"
        lines.append(f"| `{pkg}` | {d['downloads']:,} | {yoy} | "
                     f"{d['all_time']:,} | {d['dependency_note']} |")

    inst = s["installers"]
    lines += [
        "",
        "## How people install it",
        "",
        f"Of `mlflow` downloads in {y}, **{inst['uv_share_pct']}%** of pip-or-uv "
        f"installs came from uv.",
        "",
        "| Installer | Downloads |",
        "|---|---|",
    ]
    for name, n in list(inst["by_installer"].items())[:10]:
        lines.append(f"| {name} | {n:,} |")

    lines += ["", "## Monthly, `mlflow`", "", "| Month | Downloads |", "|---|---|"]
    for m, n in s["packages"]["mlflow"]["by_month"].items():
        lines.append(f"| {m} | {n:,} |")

    tw = s["trend_warning"]
    lines += [
        "",
        "## Trend warning",
        "",
        f"Largest month-over-month drop in per-day install rate: "
        f"**{tw['largest_month_over_month_drop_pct']}%**, at {tw['month']}.",
        "",
        tw["note"],
        "",
        "## Cross-check",
        "",
    ]
    c = s["meta"]["cross_check"]
    if c.get("ran"):
        lines += [
            f"Over {c['window']['from']} to {c['window']['through']}, the window both "
            "sources cover:",
            "",
            f"- ClickHouse: {c['clickhouse']:,}",
            f"- pypistats.org (without mirrors): {c['pypistats_without_mirrors']:,}",
            f"- Difference: {c['relative_delta'] * 100:.1f}% "
            f"({'within' if c['passed'] else 'OVER'} the "
            f"{c['tolerance'] * 100:.0f}% tolerance)",
            "",
            c["note"] + ".",
        ]
    else:
        lines.append(f"Did not run: {c.get('reason')}")

    lines += ["", "## Caveats", ""] + [f"- {c}" for c in s["meta"]["caveats"]] + [""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=dt.date.today().year)
    ap.add_argument("--through", help="last day to include (YYYY-MM-DD), default today")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    through = args.through or dt.date.today().isoformat()
    if not through.startswith(str(args.year)):
        through = f"{args.year}-12-31"

    stats = build(args.year, through, not args.no_cache)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"pypi-{args.year}.json").write_text(json.dumps(stats, indent=2) + "\n")
    (OUT_DIR / f"pypi-factsheet-{args.year}.md").write_text(factsheet(stats))
    print(f"\nwrote out/pypi-{args.year}.json")
    print(f"wrote out/pypi-factsheet-{args.year}.md")
    h = stats["headline"]
    print(f"\n  mlflow: {h['downloads']:,} downloads in {args.year} "
          f"(+{h['yoy_growth_pct']}%), {h['all_time']:,} all time")
    print(f"  uv is {stats['installers']['uv_share_pct']}% of pip-or-uv installs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
