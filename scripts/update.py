#!/usr/bin/env python3
"""Match Day updater: API-Sports fixtures + optional OpenRouter batch predictions."""

import json
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(ROOT, "data", "matches.json")

SPORTS_KEY = os.getenv("APISPORTS_KEY", "").strip()
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()

FOOTBALL_BASE = "https://v3.football.api-sports.io"
HOCKEY_BASE = "https://v1.hockey.api-sports.io"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Keep each run small. The free OpenRouter route can be congested or rate-limited.
AI_BATCH_SIZE = 8
AI_MAX_BATCHES = 1
HTTP_TIMEOUT = 25
TODAY = date.today()


def log(message):
    print(message, flush=True)


def read_existing():
    try:
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and isinstance(payload.get("matches"), list):
            return payload
    except (OSError, json.JSONDecodeError):
        pass
    return {"mode": "live", "updated_at": None, "matches": []}


def api_get(base, endpoint, params):
    if not SPORTS_KEY:
        raise RuntimeError("GitHub Secret APISPORTS_KEY is empty.")
    query = urlencode(params)
    req = Request(
        f"{base}{endpoint}?{query}",
        headers={"x-apisports-key": SPORTS_KEY, "Accept": "application/json"},
    )
    with urlopen(req, timeout=HTTP_TIMEOUT) as response:
        payload = json.loads(response.read().decode("utf-8"))
    errors = payload.get("errors")
    if errors:
        raise RuntimeError(f"API-Sports errors: {errors}")
    return payload.get("response", [])


def date_string(value):
    if not value:
        return ""
    return str(value)[:10]


def fetch_football():
    # API-Football requires BOTH from and to when requesting a date range.
    start = TODAY.isoformat()
    end = (TODAY + timedelta(days=7)).isoformat()
    rows = api_get(
        FOOTBALL_BASE,
        "/fixtures",
        {"from": start, "to": end, "timezone": "UTC"},
    )
    result = []
    for item in rows:
        fixture = item.get("fixture") or {}
        league = item.get("league") or {}
        teams = item.get("teams") or {}
        home = teams.get("home") or {}
        away = teams.get("away") or {}
        match_date = date_string(fixture.get("date"))
        if not home.get("name") or not away.get("name"):
            continue

        # Keep the Russian Premier League rather than importing every football league.
        league_name = str(league.get("name", "")).lower()
        country = str(league.get("country", "")).lower()
        if not (
            ("premier league" in league_name or "премьер-лига" in league_name)
            and ("russia" in country or "россия" in country)
        ):
            continue

        result.append({
            "id": f"football_{fixture.get('id')}",
            "sport": "football",
            "league": league.get("name", "РПЛ"),
            "country": league.get("country", "Россия"),
            "date": fixture.get("date"),
            "home": home.get("name"),
            "away": away.get("name"),
            "status": (fixture.get("status") or {}).get("short", ""),
            "prediction": None,
            "prediction_status": "pending",
            "source": "API-Football",
        })
    log(f"API-Football: received {len(rows)} fixtures; RPL after filtering: {len(result)}.")
    return result


def fetch_hockey():
    # The free API-Hockey plan reported that its available date window ends today.
    # Request only today; do not repeatedly request unsupported future dates.
    rows = api_get(HOCKEY_BASE, "/games", {"date": TODAY.isoformat()})
    result = []
    for item in rows:
        league = item.get("league") or {}
        teams = item.get("teams") or {}
        home = teams.get("home") or {}
        away = teams.get("away") or {}
        league_name = str(league.get("name", "")).lower()
        # Only retain KHL fixtures. Avoid dumping hundreds of unrelated leagues.
        if not ("khl" in league_name or "kontinental" in league_name):
            continue
        if not home.get("name") or not away.get("name"):
            continue

        game_id = item.get("id") or item.get("game", {}).get("id")
        game_date = item.get("date") or item.get("game", {}).get("date")
        result.append({
            "id": f"hockey_{game_id}",
            "sport": "hockey",
            "league": league.get("name", "КХЛ"),
            "country": league.get("country", "Россия"),
            "date": game_date,
            "home": home.get("name"),
            "away": away.get("name"),
            "status": item.get("status", ""),
            "prediction": None,
            "prediction_status": "pending",
            "source": "API-Hockey",
        })
    log(f"API-Hockey: received {len(rows)} games for {TODAY}; KHL after filtering: {len(result)}.")
    return result


def normalize_prediction(obj):
    if not isinstance(obj, dict):
        return None
    pick = str(obj.get("pick", "")).strip()
    reason = str(obj.get("reason", "")).strip()
    confidence = str(obj.get("confidence", "")).strip()
    if not pick or not reason:
        return None
    return {
        "pick": pick[:160],
        "reason": reason[:700],
        "confidence": confidence[:40],
    }


def openrouter_batch(matches):
    if not OPENROUTER_KEY:
        log("OPENROUTER_API_KEY is empty; skipping AI predictions.")
        return {}

    compact = []
    for m in matches:
        compact.append({
            "id": m["id"],
            "sport": m["sport"],
            "league": m.get("league"),
            "home": m["home"],
            "away": m["away"],
            "date": m.get("date"),
        })

    prompt = (
        "Ты помощник по спортивной аналитике. Для каждого матча верни осторожный "
        "предварительный прогноз только по данным, которые есть во входе. "
        "Не выдумывай форму, травмы, составы, статистику, коэффициенты или личные встречи. "
        "Если данных недостаточно, прямо укажи это в reason и выбери нейтральный вариант "
        "«Недостаточно данных для ставки». Не обещай выигрыш. "
        "Верни ТОЛЬКО JSON-массив объектов с полями id, pick, reason, confidence. "
        "Входные матчи: " + json.dumps(compact, ensure_ascii=False)
    )

    body = json.dumps({
        "model": "openrouter/free",
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "Отвечай только валидным JSON без Markdown."},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")

    req = Request(
        OPENROUTER_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {OPENROUTER_KEY}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/accessiblee/match-day",
            "X-Title": "Match Day",
        },
        method="POST",
    )

    # Retry only once, respecting Retry-After when supplied. A 429 may mean
    # free-tier quota is exhausted, so repeated rapid retries are counterproductive.
    for attempt in range(2):
        try:
            with urlopen(req, timeout=HTTP_TIMEOUT) as response:
                payload = json.loads(response.read().decode("utf-8"))
            content = payload["choices"][0]["message"]["content"]
            match = re.search(r"\[[\s\S]*\]", content)
            if not match:
                raise ValueError("OpenRouter returned no JSON array.")
            parsed = json.loads(match.group(0))
            output = {}
            for item in parsed:
                if isinstance(item, dict) and item.get("id"):
                    prediction = normalize_prediction(item)
                    if prediction:
                        output[str(item["id"])] = prediction
            return output

        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code == 429 and attempt == 0:
                retry_after = exc.headers.get("Retry-After")
                try:
                    wait_seconds = min(max(int(retry_after), 30), 90) if retry_after else 60
                except ValueError:
                    wait_seconds = 60
                log(f"OpenRouter returned 429. Waiting {wait_seconds}s before one retry.")
                time.sleep(wait_seconds)
                continue
            log(f"OpenRouter failed with HTTP {exc.code}: {detail}")
            return {}
        except (URLError, TimeoutError, ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
            log(f"OpenRouter request failed: {exc}")
            return {}
    return {}


def main():
    log("Match Day update started.")
    existing = read_existing()
    old_matches = existing.get("matches", [])

    # Drop unrelated leagues left by the previous broad hockey import.
    relevant_old = []
    for old in old_matches:
        if not isinstance(old, dict):
            continue
        sport = str(old.get("sport", "")).lower()
        league = str(old.get("league", "")).lower()
        country = str(old.get("country", "")).lower()
        if sport == "football":
            if ("premier league" in league or "премьер-лига" in league) and ("russia" in country or "россия" in country):
                relevant_old.append(old)
        elif sport == "hockey":
            if "khl" in league or "kontinental" in league or "кхл" in league:
                relevant_old.append(old)

    old_matches = relevant_old
    old_by_id = {str(m.get("id")): m for m in old_matches if m.get("id")}

    fetched = []
    try:
        fetched.extend(fetch_football())
    except Exception as exc:
        log(f"Football fetch failed: {exc}")

    try:
        fetched.extend(fetch_hockey())
    except Exception as exc:
        log(f"Hockey fetch failed: {exc}")

    # Preserve previous predictions for fixtures that were already analyzed.
    for item in fetched:
        old = old_by_id.get(str(item["id"]))
        if old and old.get("prediction"):
            item["prediction"] = old.get("prediction")
            item["prediction_status"] = old.get("prediction_status", "done")

    # Keep fixtures fetched in earlier runs if the API temporarily omits them.
    merged = {str(item["id"]): item for item in fetched}
    for old in old_matches:
        if isinstance(old, dict) and old.get("id") and str(old["id"]) not in merged:
            merged[str(old["id"])] = old

    all_matches = list(merged.values())
    needs_ai = [
        m for m in all_matches
        if m.get("prediction_status") != "done" and not m.get("prediction")
    ]
    selected = needs_ai[:AI_BATCH_SIZE * AI_MAX_BATCHES]

    log(f"Fixtures: {len(all_matches)} total; {len(needs_ai)} need AI; {len(selected)} selected.")
    if selected:
        predictions = openrouter_batch(selected)
        for item in selected:
            prediction = predictions.get(str(item["id"]))
            if prediction:
                item["prediction"] = prediction
                item["prediction_status"] = "done"
            else:
                item["prediction_status"] = "pending"

    output = {
        "mode": "live",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "matches": all_matches,
        "notes": {
            "football": "RPL fixtures from API-Football, date range today through 7 days.",
            "hockey": "KHL fixtures from API-Hockey only for today; free-plan date limits apply.",
            "ai": "OpenRouter free route; predictions may remain pending when rate-limited.",
        },
    }

    os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    remaining = sum(1 for m in all_matches if m.get("prediction_status") != "done")
    log(f"Saved {len(all_matches)} fixtures to data/matches.json.")
    log(f"Unprocessed fixtures remaining: {remaining}.")
    log("Match Day update finished.")


if __name__ == "__main__":
    main()
