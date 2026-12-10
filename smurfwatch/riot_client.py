"""Small Riot Games API client with rate limiting, retries and an on-disk cache.

A development or personal key allows 20 requests per second and 100 requests
per two minutes. The limiter stays inside both windows. Every successful GET is
written to ``cache_dir`` as JSON, so a re-run costs no API calls and the
collector can resume after a crash or an expired key.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import deque
from pathlib import Path

import requests

# Platform routing value -> regional routing value. Match-V5 uses the region.
REGION_OF_PLATFORM = {
    "na1": "americas", "br1": "americas", "la1": "americas", "la2": "americas",
    "euw1": "europe", "eun1": "europe", "tr1": "europe", "ru": "europe", "me1": "europe",
    "kr": "asia", "jp1": "asia",
    "oc1": "sea", "ph2": "sea", "sg2": "sea", "th2": "sea", "tw2": "sea", "vn2": "sea",
}
_MISSING = {"__status__": 404}


class RateLimiter:
    """Sliding-window limiter for several (count, seconds) limits at once."""

    def __init__(self, limits=((20, 1.0), (100, 120.0))):
        self.limits = tuple(limits)
        self.windows = [deque() for _ in self.limits]

    def wait(self):
        while True:
            now = time.monotonic()
            sleep_for = 0.0
            for (count, seconds), window in zip(self.limits, self.windows):
                while window and now - window[0] >= seconds:
                    window.popleft()
                if len(window) >= count:
                    sleep_for = max(sleep_for, seconds - (now - window[0]) + 0.02)
            if sleep_for <= 0:
                for window in self.windows:
                    window.append(now)
                return
            time.sleep(sleep_for)


class RiotClient:
    def __init__(self, api_key=None, platform="na1", cache_dir="data/raw/cache", verbose=False):
        self.api_key = api_key or os.environ.get("RIOT_API_KEY")
        if not self.api_key:
            raise RuntimeError("No Riot API key. Put RIOT_API_KEY in the environment or in a .env file.")
        if platform not in REGION_OF_PLATFORM:
            raise ValueError(f"Unknown platform {platform!r}; expected one of {sorted(REGION_OF_PLATFORM)}")
        self.platform = platform
        self.region = REGION_OF_PLATFORM[platform]
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.limiter = RateLimiter()
        self.session = requests.Session()
        self.session.headers["X-Riot-Token"] = self.api_key
        self.verbose = verbose
        self.calls = 0
        self.cache_hits = 0

    # ---- transport -------------------------------------------------------
    def _cache_path(self, url, params):
        key = hashlib.sha256((url + "?" + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
        return self.cache_dir / key[:2] / f"{key}.json"

    def get(self, url, params=None, use_cache=True):
        """GET a Riot endpoint. Returns parsed JSON, or None for a 404."""
        path = self._cache_path(url, params)
        if use_cache and path.exists():
            self.cache_hits += 1
            data = json.loads(path.read_text())
            return None if data == _MISSING else data
        for attempt in range(8):
            self.limiter.wait()
            try:
                resp = self.session.get(url, params=params, timeout=30)
            except requests.RequestException as exc:
                if self.verbose:
                    print(f"[riot] network error: {exc}; retrying")
                time.sleep(min(60, 2 ** attempt))
                continue
            self.calls += 1
            if resp.status_code == 200:
                data = resp.json()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data))
                return data
            if resp.status_code == 404:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(_MISSING))
                return None
            if resp.status_code == 429:
                wait = float(resp.headers.get("Retry-After", min(60, 2 ** attempt)))
                if self.verbose:
                    print(f"[riot] rate limited; sleeping {wait:.0f}s")
                time.sleep(wait)
                continue
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"Riot API key rejected (HTTP {resp.status_code}). Development keys expire after "
                    "24 hours; regenerate it or register a Personal API Key.")
            if resp.status_code >= 500:
                time.sleep(min(60, 2 ** attempt))
                continue
            resp.raise_for_status()
        raise RuntimeError(f"Gave up on {url} after repeated errors")

    def _platform(self, path):
        return f"https://{self.platform}.api.riotgames.com{path}"

    def _regional(self, path):
        return f"https://{self.region}.api.riotgames.com{path}"

    # ---- endpoints -------------------------------------------------------
    def league_entries(self, tier, division, page=1, queue="RANKED_SOLO_5x5"):
        """One page (about 205 players) of the ladder for a non-apex tier and division."""
        return self.get(self._platform(f"/lol/league/v4/entries/{queue}/{tier}/{division}"), {"page": page}) or []

    def apex_league(self, tier, queue="RANKED_SOLO_5x5"):
        """Every player in Master, Grandmaster or Challenger."""
        name = {"MASTER": "masterleagues", "GRANDMASTER": "grandmasterleagues",
                "CHALLENGER": "challengerleagues"}[tier]
        data = self.get(self._platform(f"/lol/league/v4/{name}/by-queue/{queue}"))
        entries = (data or {}).get("entries", [])
        for e in entries:
            e.setdefault("tier", tier)
        return entries

    def summoner_by_id(self, summoner_id):
        return self.get(self._platform(f"/lol/summoner/v4/summoners/{summoner_id}"))

    def league_entries_by_puuid(self, puuid, use_cache=True):
        return self.get(self._platform(f"/lol/league/v4/entries/by-puuid/{puuid}"), use_cache=use_cache)

    def league_entries_by_summoner(self, summoner_id):
        return self.get(self._platform(f"/lol/league/v4/entries/by-summoner/{summoner_id}"))

    def match_ids(self, puuid, count=100, start=0, queue=420):
        """Most recent ranked solo match ids for a player, newest first, at most 100 per call."""
        params = {"queue": queue, "type": "ranked", "start": start, "count": min(count, 100)}
        return self.get(self._regional(f"/lol/match/v5/matches/by-puuid/{puuid}/ids"), params) or []

    def match(self, match_id):
        return self.get(self._regional(f"/lol/match/v5/matches/{match_id}"))

    def timeline(self, match_id):
        """Per-minute frames and the event log for one match."""
        return self.get(self._regional(f"/lol/match/v5/matches/{match_id}/timeline"))
