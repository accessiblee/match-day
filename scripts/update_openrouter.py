import os
import json
import datetime
import urllib.request
import urllib.error
import time
from pathlib import Path

OUT = Path("data/matches.json")
TODAY = datetime.date.today()
DATE_TO = TODAY + datetime.timedelta(days=7)

# One API-Sports key is shared by the football and hockey APIs.
SPORTS_KEY = os.getenv("APISPORTS_KEY", "")
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY", "")


def get_json(url, headers=None):
    req = urllib.request.Request(
        url,
        headers=headers or {"User-Agent": "MatchDay/1.0"}
    )
    with urllib.request.urlopen(req, timeout=25) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_football():
    if not SPORTS_KEY:
        return []

    url = (
        "https://v3.football.api-sports.io/fixtures"
        f"?from={TODAY.isoformat()}&to={DATE_TO.isoformat()}"
    )
    data = get_json(url, {"x-apisports-key": SPORTS_KEY})

    out = []
    for item in data.get("response", []):
        teams = item.get("teams", {})
        league = item.get("league", {})
        fixture = item.get("fixture", {})
        home = teams.get("home", {}).get("name")
        away = teams.get("away", {}).get("name")

        if not home or not away:
            continue

        match_date = fixture.get("date") or ""
        out.append({
            "id": f"football-{fixture.get('id')}",
            "sport": "football",
            "sport_label": "ФУТБОЛ",
            "competition": league.get("name", "Футбол"),
            "home": home,
            "away": away,
            "date": match_date,
            "date_label": match_date[:16].replace("T", " ") + " UTC",
            "source": "API-Football",
            "status": fixture.get("status", {}).get("short", "NS"),
            "home_score": teams.get("home", {}).get("winner"),
            "away_score": teams.get("away", {}).get("winner")
        })

    return out


def fetch_hockey():
    if not SPORTS_KEY:
        return []

    out = []
    for day in (
        TODAY,
        TODAY + datetime.timedelta(days=1),
        TODAY + datetime.timedelta(days=2)
    ):
        url = (
            "https://v1.hockey.api-sports.io/games"
            f"?date={day.isoformat()}"
        )
        try:
            data = get_json(url, {"x-apisports-key": SPORTS_KEY})
        except Exception as error:
            print("Hockey request failed:", error)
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

            out.append({
                "id": f"hockey-{game.get('id', item.get('id'))}",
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

    return out


def ai_prediction(match):
    if not OPENROUTER_KEY:
        return None

    prompt = (
        "Ты аналитик спортивных матчей. На основе ТОЛЬКО предоставленных данных "
        "создай осторожный предматчевый прогноз на русском языке. "
        "Если данных мало, прямо напиши это и укажи prediction как "
        "'Недостаточно данных'. Не выдумывай форму, травмы, составы, личные "
        "встречи, коэффициенты или статистику. Это информационный прогноз, "
        "не гарантия результата. Верни только корректный JSON без Markdown "
        "и пояснений вокруг него в формате: "
        '{"prediction":"...", "reason":"...", "confidence": число от 1 до 99 или null}. '
        "Событие: " + json.dumps(match, ensure_ascii=False)
    )

    body = {
        "model": "openrouter/free",
        "messages": [
            {
                "role": "system",
                "content": "Отвечай по-русски. Возвращай только JSON."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.2,
        "max_tokens": 350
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

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.loads(response.read().decode("utf-8"))

        content = result["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content
                if isinstance(part, dict)
            )

        # Some models wrap JSON in Markdown fences despite the instruction.
        text = str(content).strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
            if text.endswith("```"):
                text = text[:-3].strip()

        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < start:
            raise ValueError("AI response did not contain JSON")

        obj = json.loads(text[start:end + 1])
        confidence = obj.get("confidence")
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            confidence = None
        elif not 1 <= confidence <= 99:
            confidence = None

        return {
            "prediction": str(
                obj.get("prediction", "Недостаточно данных")
            )[:180],
            "reason": str(obj.get("reason", ""))[:600],
            "confidence": confidence
        }

    except Exception as error:
        print("OpenRouter request failed:", error)
        return None


def main():
    matches = []

    try:
        matches += fetch_football()
    except Exception as error:
        print("Football request failed:", error)

    try:
        matches += fetch_hockey()
    except Exception as error:
        print("Hockey request failed:", error)

    old = {}
    if OUT.exists():
        try:
            previous_data = json.loads(OUT.read_text(encoding="utf-8"))
            old = {
                item["id"]: item
                for item in previous_data.get("matches", [])
                if item.get("id")
            }
        except Exception as error:
            print("Could not read previous matches:", error)

    final = []
    seen_ids = set()

    for match in matches:
        match_id = match.get("id")
        if not match_id or match_id in seen_ids:
            continue
        seen_ids.add(match_id)

        previous = old.get(match_id)
        if previous and previous.get("prediction"):
            for key in ("prediction", "reason", "confidence"):
                if key in previous:
                    match[key] = previous[key]
        else:
            ai = ai_prediction(match)
            if ai:
                match.update(ai)
            else:
                match.update({
                    "prediction": "Анализ пока недоступен",
                    "reason": (
                        "ИИ не вернул прогноз. Проверьте OPENROUTER_API_KEY "
                        "и доступность бесплатных моделей. Не считайте это "
                        "готовой рекомендацией."
                    ),
                    "confidence": None
                })

        final.append(match)
        time.sleep(1)

    final.sort(key=lambda item: item.get("date") or "")

    payload = {
        "mode": "live" if final and SPORTS_KEY else "setup",
        "updated_at": datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat(),
        "matches": final,
        "note": "Прогнозы носят информационный характер."
    }

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"Saved {len(final)} fixtures")


if __name__ == "__main__":
    main()
