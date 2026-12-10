"""Pull ranked-solo match histories from the Riot API and populate the CSV tables.

Run from the project folder::

    python -m smurfwatch.collect --dry-run
    python -m smurfwatch.collect --players-per-tier 15 --games-per-player 40

Stages, each resumable from the files it writes:

1. players   data/raw/players.json and data/processed/players.csv
             players sampled from the ranked ladder by tier, with their current rank
2. matches   data/processed/games.csv         one row per sampled player per game
             data/processed/matches.csv       one row per match
             data/processed/participants.csv  one row per participant per match, with
                                              end-of-game stats and decision proxies
             data/processed/snapshots.csv     one row per participant per set minute
3. ranks     data/processed/ranks.csv         current rank and season record of every account
             (run with --stage ranks)         seen in recent matches, new accounts first

Each game costs two API calls, the match and its timeline. Pass --no-timeline to
skip timelines; snapshots and decision proxies are then left empty.

Pass --max-entries N to stop once participants.csv holds N rows, one row per player
per game. Players are visited round-robin across tiers, so an early stop still
covers every tier about equally. Rerun with a higher cap to resume.

Player identifiers are salted SHA-256 hashes of the PUUID. Raw API responses stay
in data/raw/cache, which is excluded from version control.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .parse import hash_id, parse_match, parse_timeline
from .riot_client import RiotClient
from .tiers import APEX, DIVISIONS, TIERS

DEFAULT_SALT = "cs439-project"
PLAYER_FIELDS = ("tier", "division", "lp", "wins", "losses")
GAME_FIELDS = ("win", "champion", "team_position", "kills", "deaths", "assists", "early_surrender", "team_id")


def load_dotenv(path=".env"):
    """Read KEY=VALUE lines into the environment without overriding existing values."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def append_csv(rows, path: Path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, mode="a", index=False, header=not path.exists())


def existing_values(path: Path, column: str) -> set:
    if not path.exists():
        return set()
    return set(pd.read_csv(path, usecols=[column])[column].astype(str))


def count_rows(path: Path) -> int:
    if not path.exists():
        return 0
    return len(pd.read_csv(path, usecols=[0]))


def interleave_by_tier(players):
    """Order players round-robin across tiers so an early stop still covers every tier."""
    by_tier = {}
    for p in players:
        by_tier.setdefault(p["tier"], []).append(p)
    order = [t for t in TIERS if t in by_tier] + sorted(t for t in by_tier if t not in TIERS)
    out = []
    for i in range(max((len(v) for v in by_tier.values()), default=0)):
        out.extend(by_tier[t][i] for t in order if i < len(by_tier[t]))
    return out


def estimate(args, n_tiers):
    players = args.players_per_tier * n_tiers
    games = players * args.games_per_player
    if args.max_entries:
        games = min(games, -(-args.max_entries // 10))      # ten participant rows per new match
    players_used = min(players, -(-games // max(1, args.games_per_player)))
    id_calls = players_used * max(1, -(-args.games_per_player // 100))
    per_game = 1 if args.no_timeline else 2
    match_calls = games * per_game
    total = n_tiers * 4 * args.pages + players + id_calls + match_calls
    cap = f", capped at {args.max_entries:,} participant rows" if args.max_entries else ""
    print(f"Planned API calls: about {total:,} ({match_calls:,} for {games:,} games at {per_game} per game{cap}). "
          f"At 50 calls per minute that is about {total / 3000:.1f} hours before caching.")


# ---- stage 1: players -------------------------------------------------------
def sample_players(client, players_per_tier, tiers, rng, pages=1):
    players = []
    for tier in tiers:
        if tier in APEX:
            pool = client.apex_league(tier)
        else:
            pool = []
            for div in DIVISIONS:
                for page in range(1, pages + 1):
                    entries = client.league_entries(tier, div, page)
                    if not entries:
                        break
                    pool.extend(entries)
        if not pool:
            print(f"[players] no ladder entries for {tier}")
            continue
        picks = rng.sample(pool, min(players_per_tier, len(pool)))
        kept = 0
        for e in picks:
            puuid = e.get("puuid")
            if not puuid and e.get("summonerId"):
                puuid = (client.summoner_by_id(e["summonerId"]) or {}).get("puuid")
            if not puuid:
                continue
            players.append({"puuid": puuid, "tier": e.get("tier", tier), "division": e.get("rank"),
                            "lp": e.get("leaguePoints"), "wins": e.get("wins"), "losses": e.get("losses")})
            kept += 1
        print(f"[players] {tier}: pool {len(pool):,}, sampled {kept}")
    return players


# ---- stage 2: matches -------------------------------------------------------
def match_ids_for(client, puuid, games_per_player):
    ids, start = [], 0
    while len(ids) < games_per_player:
        batch = client.match_ids(puuid, count=min(100, games_per_player - len(ids)), start=start)
        if not batch:
            break
        ids.extend(batch)
        start += len(batch)
        if len(batch) < 100:
            break
    return ids


def collect_matches(client, players, games_per_player, proc: Path, salt, with_timeline=True, max_entries=None):
    paths = {name: proc / f"{name}.csv" for name in ("games", "matches", "participants", "snapshots")}
    done_players = existing_values(paths["games"], "player")
    written_matches = existing_values(paths["matches"], "match_id")
    entries = count_rows(paths["participants"])
    if max_entries is not None and entries >= max_entries:
        print(f"[matches] participants.csv already holds {entries:,} rows, at or above the cap of {max_entries:,}")
        return
    for idx, pl in enumerate(players, 1):
        h = hash_id(pl["puuid"], salt)
        if h in done_players:
            continue
        rows = {name: [] for name in paths}
        for mid in match_ids_for(client, pl["puuid"], games_per_player):
            if max_entries is not None and entries + len(rows["participants"]) >= max_entries:
                break
            m = client.match(mid)
            if not m or "info" not in m:
                continue
            match_row, parts = parse_match(m, salt)
            mine = next((p for p in parts if p["_puuid"] == pl["puuid"]), None)
            if mine is None:
                continue
            rows["games"].append({"player": h, **{k: pl.get(k) for k in ("tier", "division", "lp")},
                                  **{k: match_row[k] for k in ("match_id", "game_creation", "duration_s", "patch", "queue_id")},
                                  **{k: mine[k] for k in GAME_FIELDS}})
            if mid in written_matches:          # another sampled player already contributed this match
                continue
            written_matches.add(mid)
            proxies = {}
            if with_timeline:
                tl = client.timeline(mid)
                if tl:
                    snaps, proxies = parse_timeline(tl, parts)
                    rows["snapshots"].extend(snaps)
            rows["matches"].append(match_row)
            for p in parts:
                row = {k: v for k, v in p.items() if not k.startswith("_")}
                row.update(proxies.get(p["participant_id"], {}))
                rows["participants"].append(row)
        for name, path in paths.items():
            append_csv(rows[name], path)
        entries += len(rows["participants"])
        print(f"[matches] {idx}/{len(players)} {pl['tier']} {pl.get('division') or ''}: {len(rows['games'])} games, "
              f"{len(rows['matches'])} new matches, {entries:,} participant rows so far; "
              f"API calls {client.calls:,}, cache hits {client.cache_hits:,}", flush=True)
        if max_entries is not None and entries >= max_entries:
            print(f"[matches] stopped at the cap of {max_entries:,} participant rows", flush=True)
            break


# ---- stage 3: ranks ---------------------------------------------------------
def rank_queue(client, proc: Path, salt, recent_days, new_level):
    """Accounts to look up, from matches in the last recent_days: new accounts first, then lobby mates.

    Matches are read back from the on-disk cache, so this makes no API calls.
    """
    matches = pd.read_csv(proc / "matches.csv", usecols=["match_id", "game_creation"])
    matches["game_creation"] = pd.to_datetime(matches["game_creation"], utc=True, format="ISO8601")
    age_days = (matches["game_creation"].max() - matches["game_creation"]).dt.days
    recent = matches[age_days <= recent_days].sort_values("game_creation", ascending=False)
    first, rest, seen = [], [], set()
    for mid in recent["match_id"]:
        m = client.match(mid)
        if not m or "info" not in m:
            continue
        for p in m["info"].get("participants", []):
            puuid = p.get("puuid")
            if not puuid or puuid in seen:
                continue
            seen.add(puuid)
            item = {"puuid": puuid, "summoner_id": p.get("summonerId"), "player": hash_id(puuid, salt)}
            (first if (p.get("summonerLevel") or 0) < new_level else rest).append(item)
    return first, rest, len(recent)


def collect_ranks(client, proc: Path, salt, recent_days=60, new_level=100, max_lookups=None, dry_run=False):
    """Look up the current ranked solo entry of the accounts seen in recent matches.

    Order: accounts below new_level first, because they are the candidates for the climber
    label. Then every other participant of the same matches, most recent match first, because
    they give each lobby its rank reference. One call per account. The lookup bypasses the
    response cache so that looked_up_at is the true request time. ranks.csv makes the stage
    resumable: an account already in it is not looked up again.
    """
    ranks_path = proc / "ranks.csv"
    done = existing_values(ranks_path, "player")
    first, rest, n_matches = rank_queue(client, proc, salt, recent_days, new_level)
    todo = [it for it in first + rest if it["player"] not in done]
    if max_lookups is not None:
        todo = todo[:max_lookups]
    print(f"[ranks] {n_matches:,} matches in the last {recent_days} days: {len(first):,} accounts below level {new_level}, "
          f"then {len(rest):,} lobby mates; {len(done):,} already in ranks.csv; {len(todo):,} lookups to make, "
          f"about {len(todo) / 3000:.1f} hours at 50 calls per minute", flush=True)
    if dry_run:
        return
    rows = []
    for i, it in enumerate(todo, 1):
        entries = client.league_entries_by_puuid(it["puuid"], use_cache=False)
        if entries is None and it["summoner_id"]:
            entries = client.league_entries_by_summoner(it["summoner_id"])
        solo = next((e for e in (entries or []) if e.get("queueType") == "RANKED_SOLO_5x5"), None) or {}
        rows.append({"player": it["player"], "tier": solo.get("tier"), "division": solo.get("rank"),
                     "lp": solo.get("leaguePoints"), "wins": solo.get("wins"), "losses": solo.get("losses"),
                     "hot_streak": solo.get("hotStreak"), "fresh_blood": solo.get("freshBlood"),
                     "veteran": solo.get("veteran"), "inactive": solo.get("inactive"),
                     "ranked_solo_found": bool(solo),
                     "looked_up_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        if len(rows) >= 25 or i == len(todo):
            append_csv(rows, ranks_path)
            rows = []
        if i % 100 == 0 or i == len(todo):
            print(f"[ranks] {i:,}/{len(todo):,} looked up; API calls {client.calls:,}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--players-per-tier", type=int, default=15)
    ap.add_argument("--games-per-player", type=int, default=40)
    ap.add_argument("--tiers", nargs="+", default=TIERS, choices=TIERS, metavar="TIER")
    ap.add_argument("--pages", type=int, default=1, help="ladder pages per division to sample from, about 205 players each")
    ap.add_argument("--rank-days", type=int, default=60,
                    help="ranks stage: look up accounts from matches at most this many days older than the newest match")
    ap.add_argument("--rank-new-level", type=int, default=100,
                    help="ranks stage: accounts below this summoner level are looked up first")
    ap.add_argument("--max-lookups", type=int, default=None, help="ranks stage: stop after this many lookups")
    ap.add_argument("--no-timeline", action="store_true", help="skip timelines: one call per game, no snapshots or proxies")
    ap.add_argument("--max-entries", type=int, default=None,
                    help="stop once participants.csv holds this many rows, one per player per game; rerun with a higher cap to resume")
    ap.add_argument("--platform", default="na1")
    ap.add_argument("--out", default="data")
    ap.add_argument("--salt", default=os.environ.get("SMURFWATCH_SALT", DEFAULT_SALT))
    ap.add_argument("--seed", type=int, default=439)
    ap.add_argument("--stage", choices=["all", "matches", "ranks"], default="all",
                    help="all and matches collect games; ranks is a separate lookup pass over recent matches")
    ap.add_argument("--dry-run", action="store_true", help="print the call estimate and exit")
    args = ap.parse_args(argv)

    load_dotenv()
    out = Path(args.out)
    raw, proc = out / "raw", out / "processed"
    raw.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)
    if args.stage == "ranks":
        client = RiotClient(platform=args.platform, cache_dir=raw / "cache", verbose=True)
        collect_ranks(client, proc, args.salt, recent_days=args.rank_days, new_level=args.rank_new_level,
                      max_lookups=args.max_lookups, dry_run=args.dry_run)
        print(f"Done. API calls made: {client.calls:,}; cache hits: {client.cache_hits:,}")
        return 0
    estimate(args, len(args.tiers))
    if args.dry_run:
        return 0

    client = RiotClient(platform=args.platform, cache_dir=raw / "cache", verbose=True)
    players_path = raw / "players.json"
    if players_path.exists():
        players = json.loads(players_path.read_text())
        print(f"[players] reusing {len(players)} sampled players from {players_path}")
    else:
        players = sample_players(client, args.players_per_tier, args.tiers, random.Random(args.seed), args.pages)
        players_path.write_text(json.dumps(players, indent=1))
        pd.DataFrame([{"player": hash_id(p["puuid"], args.salt), **{k: p.get(k) for k in PLAYER_FIELDS}}
                      for p in players]).to_csv(proc / "players.csv", index=False)
        print(f"[players] sampled {len(players)} players -> {proc / 'players.csv'}")

    players = interleave_by_tier(players)
    if args.stage in ("all", "matches"):
        collect_matches(client, players, args.games_per_player, proc, args.salt,
                        with_timeline=not args.no_timeline, max_entries=args.max_entries)
    print(f"Done. API calls made: {client.calls:,}; cache hits: {client.cache_hits:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
