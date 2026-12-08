"""Draw the GitHub contribution graph as a cooling 2D Ising model.

Each day on the calendar is a spin. The animation starts hot (random spins),
cools through the critical temperature so domains form and coarsen, then
switches on a local field that points up on days with contributions and down
on days without. The spins align to the field and the real contribution graph
appears. It holds for a moment, then the loop starts over.

Writes two SVGs (light and dark). Standard library only.

    GITHUB_TOKEN=... python ising/ising.py lance-lii dist/
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import urllib.request
from pathlib import Path

QUERY = """
query($login: String!) {
  user(login: $login) {
    contributionsCollection {
      contributionCalendar {
        totalContributions
        weeks { contributionDays { date contributionCount contributionLevel weekday } }
      }
    }
  }
}
"""

LEVELS = {"NONE": 0, "FIRST_QUARTILE": 1, "SECOND_QUARTILE": 2, "THIRD_QUARTILE": 3, "FOURTH_QUARTILE": 4}

# GitHub's own contribution palettes, index 0 = empty day.
PALETTES = {
    "light": {"cells": ["#ebedf0", "#9be9a8", "#40c463", "#30a14e", "#216e39"], "text": "#57606a", "accent": "#1a7f37"},
    "dark": {"cells": ["#161b22", "#0e4429", "#006d32", "#26a641", "#39d353"], "text": "#8b949e", "accent": "#39d353"},
}

CELL, GAP, LEFT, TOP = 11, 3, 2, 2
FRAME_SECONDS = 0.18
J = 1.0


def fetch_profile(login: str) -> tuple[list[list[dict | None]], int]:
    """Read the calendar from the public profile page, the same numbers visitors see.

    The GraphQL calendar can lag the profile by a few contributions, so this is the
    first choice and the API is the fallback.
    """
    req = urllib.request.Request(
        f"https://github.com/users/{login}/contributions", headers={"User-Agent": "ising-contributions"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8")
    counts = {}
    for cid, text in re.findall(r'<tool-tip[^>]*\bfor="(contribution-day-component-\d+-\d+)"[^>]*>([^<]*)', html):
        m = re.match(r"\s*(\d+|No) contributions?", text)
        if m:
            counts[cid] = 0 if m.group(1) == "No" else int(m.group(1))
    names = list(LEVELS)
    cells: dict[int, list[dict | None]] = {}
    for tag in re.findall(r"<td\b[^>]*ContributionCalendar-day[^>]*>", html):
        date = re.search(r'data-date="([\d-]+)"', tag)
        level = re.search(r'data-level="(\d)"', tag)
        cid = re.search(r'id="(contribution-day-component-(\d+)-(\d+))"', tag)
        if not (date and level and cid) or cid.group(1) not in counts:
            continue
        weekday, week = int(cid.group(2)), int(cid.group(3))
        cells.setdefault(week, [None] * 7)[weekday] = {
            "date": date.group(1),
            "contributionCount": counts[cid.group(1)],
            "contributionLevel": names[int(level.group(1))],
            "weekday": weekday,
        }
    if len(cells) < 50:
        raise ValueError(f"profile page parsed to {len(cells)} weeks")
    grid = [cells[w] for w in sorted(cells)]
    total = sum(d["contributionCount"] for col in grid for d in col if d)
    m = re.search(r"([\d,]+)\s+contributions?\s+in the last year", html)
    if m and int(m.group(1).replace(",", "")) != total:
        raise ValueError(f"profile says {m.group(1)}, days add up to {total}")
    return grid, total


def fetch(login: str, token: str) -> tuple[list[list[dict | None]], int]:
    """Return a 53x7 grid (week, weekday) of day dicts and the yearly total."""
    body = json.dumps({"query": QUERY, "variables": {"login": login}}).encode()
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=body,
        headers={"Authorization": f"bearer {token}", "Content-Type": "application/json", "User-Agent": "ising-contributions"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.load(resp)
    if "errors" in data:
        raise SystemExit(f"GitHub API error: {data['errors']}")
    cal = data["data"]["user"]["contributionsCollection"]["contributionCalendar"]
    grid: list[list[dict | None]] = []
    for week in cal["weeks"]:
        col: list[dict | None] = [None] * 7
        for day in week["contributionDays"]:
            col[day["weekday"]] = day
        grid.append(col)
    return grid, cal["totalContributions"]


def schedule() -> list[tuple[float, float, str]]:
    """(temperature, field strength, caption) for each frame."""
    frames: list[tuple[float, float, str]] = []
    frames += [(8.0, 0.0, "T = 8.0  ·  hot, disordered")] * 8
    steps = 26
    for i in range(steps):  # cool from 3.5 to 1.2 through Tc ~ 2.27
        t = 3.5 * (1.2 / 3.5) ** (i / (steps - 1))
        frames.append((t, 0.0, f"T = {t:.2f}  ·  {'cooling' if t > 2.27 else 'domains form'}"))
    for i in range(14):  # field on: the contributions pull their spins up
        h = 0.4 + 4.6 * i / 13
        frames.append((1.0, h, f"h = {h:.1f}  ·  field from contributions"))
    frames += [(0.0, 5.0, "ground state  ·  this year on GitHub")] * 22
    return frames


def simulate(field_sign: list[list[int]], seed: int) -> list[list[list[int]]]:
    """Metropolis dynamics; returns the spin grid after each frame."""
    rng = random.Random(seed)
    w, hgt = len(field_sign), 7
    alive = [(x, y) for x in range(w) for y in range(hgt) if field_sign[x][y] != 0]
    spin = [[rng.choice((-1, 1)) if field_sign[x][y] else 0 for y in range(hgt)] for x in range(w)]
    out = []
    for temp, h, _ in schedule():
        if temp == 0.0:  # ground state in a field stronger than 4J: spins equal the field
            spin = [[field_sign[x][y] for y in range(hgt)] for x in range(w)]
        else:
            for _ in range(2 * len(alive)):  # two sweeps per frame
                x, y = alive[rng.randrange(len(alive))]
                nb = 0
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < hgt:
                        nb += spin[nx][ny]
                d_e = 2 * spin[x][y] * (J * nb + h * field_sign[x][y])
                if d_e <= 0 or rng.random() < math.exp(-d_e / temp):
                    spin[x][y] = -spin[x][y]
        out.append([col[:] for col in spin])
    return out


def render(grid, total: int, frames, theme: str) -> str:
    pal = PALETTES[theme]
    w = len(grid)
    width = LEFT + w * (CELL + GAP)
    height = TOP + 7 * (CELL + GAP) + 22
    n = len(frames)
    dur = f"{n * FRAME_SECONDS:.2f}s"
    sched = schedule()
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">',
        f"<title>Contribution graph as a cooling Ising model: {total} contributions in the last year</title>",
    ]
    for x, col in enumerate(grid):
        for y, day in enumerate(col):
            if day is None:
                continue
            up = pal["cells"][max(1, LEVELS[day["contributionLevel"]])]
            down = pal["cells"][0]
            seq = [up if f[x][y] > 0 else down for f in frames]
            px, py = LEFT + x * (CELL + GAP), TOP + y * (CELL + GAP)
            # keep only the frames where the color changes; discrete keyTimes hold it until the next one
            keep = [i for i in range(n) if i == 0 or seq[i] != seq[i - 1]]
            values = ";".join(seq[i] for i in keep)
            times = ";".join(f"{i / n:.4g}" for i in keep)
            parts.append(
                f'<rect x="{px}" y="{py}" width="{CELL}" height="{CELL}" rx="2" fill="{seq[-1]}">'
                f'<animate attributeName="fill" values="{values}" keyTimes="{times}" dur="{dur}" calcMode="discrete" repeatCount="indefinite"/></rect>'
            )
    # caption: one text per run of identical captions, shown with a discrete opacity animation
    runs: list[tuple[str, int, int]] = []
    for i, (_, _, cap) in enumerate(sched):
        if runs and runs[-1][0] == cap:
            runs[-1] = (cap, runs[-1][1], i + 1)
        else:
            runs.append((cap, i, i + 1))
    ty = TOP + 7 * (CELL + GAP) + 14
    for cap, a, b in runs:
        vals = ";".join("1" if a <= i < b else "0" for i in range(n))
        parts.append(
            f'<text x="{LEFT}" y="{ty}" fill="{pal["text"]}" opacity="{1 if a <= n - 1 < b else 0}">{cap}'
            f'<animate attributeName="opacity" values="{vals}" dur="{dur}" calcMode="discrete" repeatCount="indefinite"/></text>'
        )
    parts.append(
        f'<text x="{width - 2}" y="{ty}" fill="{pal["text"]}" text-anchor="end">'
        f'<tspan fill="{pal["accent"]}">{total}</tspan> contributions · 2D Ising, Metropolis</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    login = sys.argv[1] if len(sys.argv) > 1 else "lance-lii"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "dist")
    try:
        grid, total = fetch_profile(login)
        source = "profile page"
    except Exception as err:  # page layout changed or unreachable: use the API
        print(f"profile page unusable ({err}); falling back to the GraphQL API")
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if not token:
            raise SystemExit("Set GITHUB_TOKEN")
        grid, total = fetch(login, token)
        source = "GraphQL API"
    field_sign = [[0 if d is None else (1 if d["contributionCount"] > 0 else -1) for d in col] for col in grid]
    last = next(d["date"] for col in reversed(grid) for d in reversed(col) if d)
    frames = simulate(field_sign, seed=int(last.replace("-", "")))
    out.mkdir(parents=True, exist_ok=True)
    for theme in PALETTES:
        (out / f"ising-{theme}.svg").write_text(render(grid, total, frames, theme), encoding="utf-8")
    print(f"{total} contributions ({source}), {len(frames)} frames -> {out}")


if __name__ == "__main__":
    main()
