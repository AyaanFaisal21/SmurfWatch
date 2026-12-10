"""Flatten Match-V5 match and timeline JSON into rows for the CSV tables.

matches.csv       one row per match
participants.csv  one row per participant per match: end-of-game stats, selected
                  Riot "challenges" fields (prefix ch_), and the decision proxies
                  computed from the timeline
snapshots.csv     one row per participant per set minute: gold, XP, CS, level,
                  damage, kills, deaths and assists so far, lane-opponent and
                  team-relative differences, map position

Decision proxies, per participant per game. Both are relative measures that the
analysis compares with the tier and role baseline:

* downtime farming: CS and gold gained per minute during minutes 2 to 20 in which
  the player had no kill, death or assist and took part in no objective. This is
  the "gold-optimal downtime" idea in its simplest measurable form.
* objective presence: share of the team's dragon, herald, grub, baron, tower and
  inhibitor takes where the player was the killer, an assist, or within
  PRESENCE_RADIUS map units at the nearest one-minute frame; and the same share
  for the enemy team's takes, which measures defending presence.
"""
from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta, timezone

SNAPSHOT_MINUTES = (5, 10, 14, 15, 20, 25, 30)
PRESENCE_RADIUS = 2500.0        # map units; Summoner's Rift is about 15000 by 15000
DOWNTIME_START_MIN = 2
DOWNTIME_END_MIN = 20
OBJECTIVE_EVENT_TYPES = ("ELITE_MONSTER_KILL", "BUILDING_KILL")

CHALLENGE_FIELDS = (
    "kda", "killParticipation", "damagePerMinute", "goldPerMinute", "visionScorePerMinute",
    "laneMinionsFirst10Minutes", "jungleCsBefore10Minutes", "maxCsAdvantageOnLaneOpponent",
    "maxLevelLeadLaneOpponent", "laningPhaseGoldExpAdvantage", "earlyLaningPhaseGoldExpAdvantage",
    "soloKills", "turretPlatesTaken", "skillshotsDodged", "skillshotsHit", "dodgeSkillShotsSmallWindow",
    "teamDamagePercentage", "damageTakenOnTeamPercentage", "controlWardsPlaced", "wardTakedowns",
    "effectiveHealAndShielding", "enemyJungleMonsterKills", "scuttleCrabKills", "multikills",
    "takedownsFirstXMinutes", "deathsByEnemyChamps", "bountyGold",
)
SNAPSHOT_STATS = ("total_gold", "current_gold", "xp", "level", "cs", "damage_to_champions", "x", "y")


def hash_id(value, salt):
    return hashlib.sha256((salt + str(value)).encode()).hexdigest()[:16]


def _ts(ms):
    return datetime.fromtimestamp((ms or 0) / 1000.0, tz=timezone.utc)


def parse_match(m, salt):
    """Return (match_row, participant_rows). Participant rows keep the raw puuid under _puuid."""
    info = m["info"]
    duration = float(info.get("gameDuration") or 0)
    if "gameEndTimestamp" not in info:          # old matches report milliseconds
        duration /= 1000.0
    created = _ts(info.get("gameCreation"))
    ended = _ts(info["gameEndTimestamp"]) if info.get("gameEndTimestamp") else created + timedelta(seconds=duration)
    winning = next((t.get("teamId") for t in info.get("teams", []) if t.get("win")), None)
    match_row = {
        "match_id": m["metadata"]["matchId"],
        "game_creation": created.isoformat(),
        "game_end": ended.isoformat(),
        "duration_s": duration,
        "patch": ".".join(str(info.get("gameVersion", "")).split(".")[:2]),
        "queue_id": info.get("queueId"),
        "map_id": info.get("mapId"),
        "platform": info.get("platformId"),
        "end_result": info.get("endOfGameResult"),
        "winning_team": winning,
    }
    parts = []
    for p in info.get("participants", []):
        ch = p.get("challenges") or {}
        row = {
            "_puuid": p.get("puuid"),
            "_summoner_id": p.get("summonerId"),
            "match_id": match_row["match_id"],
            "participant_id": p.get("participantId"),
            "player": hash_id(p.get("puuid", ""), salt),
            "team_id": p.get("teamId"),
            "win": bool(p.get("win")),
            "champion": p.get("championName"),
            "champion_id": p.get("championId"),
            "team_position": p.get("teamPosition"),
            "summoner_level": p.get("summonerLevel"),
            "champ_level": p.get("champLevel"),
            "kills": p.get("kills"),
            "deaths": p.get("deaths"),
            "assists": p.get("assists"),
            "gold_earned": p.get("goldEarned"),
            "minions_killed": p.get("totalMinionsKilled"),
            "neutral_minions_killed": p.get("neutralMinionsKilled"),
            "damage_to_champions": p.get("totalDamageDealtToChampions"),
            "damage_taken": p.get("totalDamageTaken"),
            "vision_score": p.get("visionScore"),
            "wards_placed": p.get("wardsPlaced"),
            "wards_killed": p.get("wardsKilled"),
            "control_wards_placed": p.get("detectorWardsPlaced"),
            "time_played_s": p.get("timePlayed"),
            "early_surrender": bool(p.get("gameEndedInEarlySurrender", False)),
            "surrender": bool(p.get("gameEndedInSurrender", False)),
        }
        for field in CHALLENGE_FIELDS:
            row["ch_" + field] = ch.get(field)
        parts.append(row)
    return match_row, parts


def parse_timeline(tl, participants):
    """Return (snapshot_rows, proxies). proxies maps participant_id -> decision proxy columns.

    participants are the rows from parse_match; they supply team and lane position.
    """
    info = tl.get("info") or {}
    frames = info.get("frames") or []
    if not frames or not participants:
        return [], {}
    interval = float(info.get("frameInterval") or 60000)
    by_pid = {p["participant_id"]: p for p in participants}
    team_of = {pid: p["team_id"] for pid, p in by_pid.items()}

    opponent = {}
    for pid, p in by_pid.items():
        cands = [q["participant_id"] for q in participants
                 if q["team_id"] != p["team_id"] and p["team_position"] and q["team_position"] == p["team_position"]]
        opponent[pid] = cands[0] if len(cands) == 1 else None

    frame_at = {}
    for fr in frames:                       # keep the first frame seen for each minute label
        ts = fr.get("timestamp", 0)
        minute = int(round(ts / interval))
        if abs(ts - minute * interval) > 0.1 * interval:   # the end-of-game frame falls between labels
            continue
        frame_at.setdefault(minute, fr)
    if not frame_at:
        return [], {}
    last_minute = max(frame_at)
    events = [e for fr in frames for e in fr.get("events", [])]
    kills = [e for e in events if e.get("type") == "CHAMPION_KILL"]
    objectives = [e for e in events if e.get("type") in OBJECTIVE_EVENT_TYPES]

    def pframe(minute, pid):
        fr = frame_at.get(minute)
        return None if fr is None else (fr.get("participantFrames") or {}).get(str(pid))

    def stat(minute, pid):
        f = pframe(minute, pid)
        if f is None:
            return None
        pos = f.get("position") or {}
        return {
            "total_gold": f.get("totalGold"),
            "current_gold": f.get("currentGold"),
            "xp": f.get("xp"),
            "level": f.get("level"),
            "cs": (f.get("minionsKilled") or 0) + (f.get("jungleMinionsKilled") or 0),
            "damage_to_champions": (f.get("damageStats") or {}).get("totalDamageDoneToChampions"),
            "x": pos.get("x"),
            "y": pos.get("y"),
        }

    def assists_of(e):
        return e.get("assistingParticipantIds") or []

    def kda_until(pid, ts):
        k = d = a = 0
        for e in kills:
            if e.get("timestamp", 0) > ts:
                continue
            k += e.get("killerId") == pid
            d += e.get("victimId") == pid
            a += pid in assists_of(e)
        return k, d, a

    # ---- snapshots at set minutes ------------------------------------------
    snapshot_rows = []
    for minute in SNAPSHOT_MINUTES:
        if minute > last_minute:
            continue
        stats = {pid: stat(minute, pid) for pid in by_pid}
        team_gold = {}
        for pid, s in stats.items():
            if s and s["total_gold"] is not None:
                team_gold[team_of[pid]] = team_gold.get(team_of[pid], 0) + s["total_gold"]
        ts = minute * interval
        for pid, p in by_pid.items():
            s = stats[pid]
            if s is None:
                continue
            o = stats.get(opponent[pid]) if opponent[pid] else None

            def diff(key, s=s, o=o):
                return None if (o is None or s[key] is None or o[key] is None) else s[key] - o[key]

            k, d, a = kda_until(pid, ts)
            tg = team_gold.get(team_of[pid])
            snapshot_rows.append({
                "match_id": p["match_id"], "player": p["player"], "participant_id": pid,
                "team_id": p["team_id"], "team_position": p["team_position"], "minute": minute,
                **{key: s[key] for key in SNAPSHOT_STATS},
                "kills": k, "deaths": d, "assists": a,
                "gold_diff_lane": diff("total_gold"), "xp_diff_lane": diff("xp"),
                "cs_diff_lane": diff("cs"), "level_diff_lane": diff("level"),
                "team_gold_share": (s["total_gold"] / tg) if (tg and s["total_gold"] is not None) else None,
            })

    # ---- decision proxies ---------------------------------------------------
    def involved_minutes(pid):
        mins = set()
        for e in kills:
            if e.get("killerId") == pid or e.get("victimId") == pid or pid in assists_of(e):
                mins.add(int(e.get("timestamp", 0) // interval))
        for e in objectives:
            if e.get("killerId") == pid or pid in assists_of(e):
                mins.add(int(e.get("timestamp", 0) // interval))
        return mins

    def taker_team(e):
        if e.get("type") == "BUILDING_KILL":        # teamId is the team that lost the building
            owner = e.get("teamId")
            if owner in (100, 200):
                return 300 - owner
        if e.get("killerTeamId") in (100, 200):
            return e.get("killerTeamId")
        return team_of.get(e.get("killerId"))

    def present(pid, e):
        if e.get("killerId") == pid or pid in assists_of(e):
            return True
        pos = e.get("position") or {}
        f = pframe(min(int(round(e.get("timestamp", 0) / interval)), last_minute), pid)
        ppos = (f or {}).get("position") or {}
        if pos.get("x") is None or ppos.get("x") is None:
            return False
        return math.hypot(ppos["x"] - pos["x"], ppos["y"] - pos["y"]) <= PRESENCE_RADIUS

    minutes_played = frames[-1].get("timestamp", 0) / 60000.0
    proxies = {}
    for pid in by_pid:
        busy = involved_minutes(pid)
        end_min = min(DOWNTIME_END_MIN, last_minute)
        cs_gain, gold_gain = [], []
        for m0 in range(DOWNTIME_START_MIN, end_min):
            if m0 in busy:
                continue
            a_, b_ = stat(m0, pid), stat(m0 + 1, pid)
            if not a_ or not b_ or a_["total_gold"] is None or b_["total_gold"] is None:
                continue
            cs_gain.append(b_["cs"] - a_["cs"])
            gold_gain.append(b_["total_gold"] - a_["total_gold"])
        team = team_of[pid]
        own_obj = [e for e in objectives if taker_team(e) == team]
        enemy_obj = [e for e in objectives if taker_team(e) not in (None, team)]
        last = (frames[-1].get("participantFrames") or {}).get(str(pid)) or {}
        last_cs = (last.get("minionsKilled") or 0) + (last.get("jungleMinionsKilled") or 0)
        proxies[pid] = {
            "downtime_minutes": len(cs_gain),
            "downtime_cs_per_min": sum(cs_gain) / len(cs_gain) if cs_gain else None,
            "downtime_gold_per_min": sum(gold_gain) / len(gold_gain) if gold_gain else None,
            "combat_minutes": sum(1 for mnt in busy if DOWNTIME_START_MIN <= mnt < end_min),
            "cs_per_min": last_cs / minutes_played if minutes_played else None,
            "gold_per_min": (last.get("totalGold") / minutes_played)
                            if (minutes_played and last.get("totalGold") is not None) else None,
            "team_objectives": len(own_obj),
            "objective_presence_share": sum(present(pid, e) for e in own_obj) / len(own_obj) if own_obj else None,
            "enemy_objectives": len(enemy_obj),
            "enemy_objective_presence_share": sum(present(pid, e) for e in enemy_obj) / len(enemy_obj) if enemy_obj else None,
        }
    return snapshot_rows, proxies
