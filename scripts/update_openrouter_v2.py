import os
import json
import datetime
import urllib.request
import time
from pathlib import Path

OUT = Path("data/matches.json")
TODAY = datetime.date.today()
DATE_TO = TODAY + datetime.timedelta(days=7)

SPORTS_KEY = os.getenv("APISPORTS_KEY", "")
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY", "")

AI_BATCH_SIZE = 8
AI_MAX_BATCHES_PER_RUN = 2
HTTP_TIMEOUT = 30


def get_json(url, headers=None):
    request = urllib.request.Request(
        url, headers=headers or {"User-Agent": "MatchDay/1.0"}
    )
    with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_football():
    if not SPORTS_KEY:
        print("Football skipped: APISPORTS_KEY is missing.")
        return []

    url = (
        "https://v3.football.api-sports.io/fixtures"
        f"?from={TODAY.isoformat()}&to={DATE_TO.isoformat()}"
    )
    data = get_json(url, {"x-apisports-key": SPORTS_KEY})
    if data.get("errors"):
        raise RuntimeError(f"API-Football errors: {data['errors']}")

    matches = []
    for item in data.get("response", []):
        teams = item.get("teams", {})
        league = item.get("league", {})
        fixture = item.get("fixture", {})
        home = teams.get("home", {}).get("name")
        away = teams.get("away", {}).get("name")
        if not home or not away:
            continue

        match_date = fixture.get("date") or ""
        matches.append({
            "id": f"football-{fixture.get('id')}",
            "sport": "football",
            "sport_label": "ФУТБОЛ",
            "competition": league.get("name", "Футбол"),
            "home": home,
            "away": away,
            "date": match_date,
            "date_label": match_date[:16].replace("T", " ") + " UTC",
            "source": "API-Football",
            "status": fixture.get("status", {}).get("short", "NS")
        })

    print(f"API-Football: received {len(matches)} fixtures.")
    return matches


def fetch_hockey():
    if not SPORTS_KEY:
        print("Hockey skipped: APISPORTS_KEY is missing.")
        return []

    matches = []
    for offset in range(3):
        day = TODAY + datetime.timedelta(days=offset)
        url = f"https://v1.hockey.api-sports.io/games?date={day.isoformat()}"
        try:
            data = get_json(url, {"x-apisports-key": SPORTS_KEY})
            if data.get("errors"):
                print(f"API-Hockey errors for {day}: {data['errors']}")
                continue
        except Exception as error:
            print(f"API-Hockey request failed for {day}: {error}")
            continue

        for item in data.get("response", []):
            teams = item.get("teams", {})
            home = teams.get("home", {}).get("name")
            away = teams.get("away", {}).get("name")
            if not home or not away:
                continue

            league = item.get("league", {})
            game = item.get("game", {})
            match_date = game.get("date", item.get("date", "")) or ""
            game_id = game.get("id", item.get("id"))
            matches.append({
                "id": f"hockey-{game_id}",
                "sport": "hockey",
                "sport_label": "ХОККЕЙ",
                "competition": league.get("name", "Хоккей"),
                "home": home,
                "away": away,
                "date": match_date,
                "date_label": str(match_date)[:16].replace("T", " ") + " UTC",
                "source": "API-Hockey",
                "status": game.get("status", {}).get("short", "NS")
            })
        time.sleep(1)

    print(f"API-Hockey: received {len(matches)} fixtures.")
    return matches


def parse_json_array(text):
    text = str(text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text[:-3].strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("AI response did not contain a JSON array.")
    return json.loads(text[start:end + 1])


def ai_predictions_batch(batch):
    if not OPENROUTER_KEY:
        print("AI skipped: OPENROUTER_API_KEY is missing.")
        return {}

    compact = [{
        "id": m["id"],
        "sport": m.get("sport"),
        "competition": m.get("competition"),
        "home": m.get("home"),
        "away": m.get("away"),
        "date": m.get("date")
    } for m in batch]

    prompt = (
        "Для каждого матча подготовь осторожный предматчевый комментарий "
        "на русском. Используй ТОЛЬКО данные из списка. В них нет формы, "
        "составов, травм, статистики и коэффициентов: не выдумывай их. "
        "Если данных мало, prediction='Недостаточно данных' и объясни это. "
        "Не обещай выигрыш и не называй ставку гарантированной. "
        "Верни только JSON-массив, по одному объекту на каждый точный id: "
        '[{"id":"...","prediction":"...","reason":"...",'
        '"confidence":null}]. confidence: число 1–99 или null. '
        "Не пропускай матчи. Список: " + json.dumps(compact, ensure_ascii=False)
    )

    body = {
        "model": "openrouter/free",
        "messages": [
            {"role": "system", "content": "Отвечай по-русски. Только валидный JSON."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 1400
    }

    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENROUTER_KEY}",
            "HTTP-Referer": "https://github.com/accessiblee/match-day",
            "X-Title": "Match Day"
        },
        method="POST"
    )

    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
                result = json.loads(response.read().decode("utf-8"))

            content = result["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )

            parsed = parse_json_array(content)
            allowed = {m["id"] for m in batch}
            output = {}

            for item in parsed:
                if not isinstance(item, dict) or item.get("id") not in allowed:
                    continue
                confidence = item.get("confidence")
                if (
                    not isinstance(confidence, (int, float))
                    or isinstance(confidence, bool)
                    or not 1 <= confidence <= 99
                ):
                    confidence = None

                output[item["id"]] = {
                    "prediction": str(item.get("prediction", "Недостаточно данных"))[:180],
                    "reason": str(item.get("reason", ""))[:600],
                    "confidence": confidence
                }

            print(f"OpenRouter: {len(output)}/{len(batch)} predictions received.")
            return output

        except Exception as error:
            print(f"OpenRouter attempt {attempt + 1} failed: {error}")
            if attempt == 0:
                time.sleep(3)

    return {}


def has_completed_prediction(previous):
    prediction = str(previous.get("prediction", "")).strip()
    if not prediction:
        return False
    pending_phrases = (
        "Ожидает анализа",
        "Анализ ожидает",
        "Анализ пока недоступен",
        "Автоматический анализ не получен"
    )
    return not any(phrase in prediction for phrase in pending_phrases)


def main():
    print("Match Day update started.")
    matches = []

    try:
        matches.extend(fetch_football())
    except Exception as error:
        print(f"Football fetch failed: {error}")

    try:
        matches.extend(fetch_hockey())
    except Exception as error:
        print(f"Hockey fetch failed: {error}")

    old = {}
    if OUT.exists():
        try:
            old_data = json.loads(OUT.read_text(encoding="utf-8"))
            old = {
                item["id"]: item for item in old_data.get("matches", [])
                if item.get("id")
            }
        except Exception as error:
            print(f"Could not read previous matches: {error}")

    unique = {}
    for match in matches:
        if match.get("id"):
            unique.setdefault(match["id"], match)
    final = list(unique.values())

    pending = []
    for match in final:
        previous = old.get(match["id"], {})
        if has_completed_prediction(previous):
            for key in ("prediction", "reason", "confidence"):
                if key in previous:
                    match[key] = previous[key]
        else:
            pending.append(match)

    selected = pending[:AI_BATCH_SIZE * AI_MAX_BATCHES_PER_RUN]
    print(
        f"Fixtures: {len(final)} total; {len(pending)} need AI; "
        f"{len(selected)} selected for this run."
    )

    selected_ids = {m["id"] for m in selected}
    for match in pending:
        match.update({
            "prediction": "Ожидает анализа ИИ",
            "reason": "Матч ожидает обработки. Если ИИ недоступен, анализ повторится при следующем запуске.",
            "confidence": None
        })

    for start in range(0, len(selected), AI_BATCH_SIZE):
        batch = selected[start:start + AI_BATCH_SIZE]
        predictions = ai_predictions_batch(batch)
        for match in batch:
            if match["id"] in predictions:
                match.update(predictions[match["id"]])
            else:
                match.update({
                    "prediction": "Ожидает анализа ИИ",
                    "reason": "ИИ не вернул ответ в этот раз. Повторная попытка будет при следующем обновлении.",
                    "confidence": None
                })
        time.sleep(2)

    final.sort(key=lambda item: item.get("date") or "")
    payload = {
        "mode": "live" if final and SPORTS_KEY else "setup",
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "matches": final,
        "note": "Прогнозы носят информационный характер, не гарантия результата."
    }

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(final)} fixtures to {OUT}.")
    print(f"Unprocessed fixtures remaining: {len(pending) - len(selected)}.")
    print("Match Day update finished.")


if __name__ == "__main__":
    main()
