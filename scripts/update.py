import os, json, datetime, urllib.request, urllib.error, time
from pathlib import Path

OUT = Path("data/matches.json")
TODAY = datetime.date.today()
DATE_TO = TODAY + datetime.timedelta(days=7)
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
SPORTS_KEY = os.getenv("APISPORTS_KEY", "")

def get_json(url, headers=None):
    req=urllib.request.Request(url, headers=headers or {"User-Agent":"MatchDay/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))

def fetch_football():
    if not SPORTS_KEY: return []
    # API-Football free tier: 100 requests/day. One compact fixtures request.
    url=f"https://v3.football.api-sports.io/fixtures?from={TODAY}&to={DATE_TO}"
    data=get_json(url, {"x-apisports-key":SPORTS_KEY})
    out=[]
    for x in data.get("response",[]):
        teams=x.get("teams",{}); league=x.get("league",{}); fixture=x.get("fixture",{})
        h=teams.get("home",{}).get("name"); a=teams.get("away",{}).get("name")
        if not h or not a: continue
        out.append({"id":f"football-{fixture.get('id')}","sport":"football","sport_label":"ФУТБОЛ",
          "competition":league.get("name","Футбол"),"home":h,"away":a,"date":fixture.get("date"),
          "date_label":fixture.get("date","")[:16].replace("T"," ")+" UTC","source":"API-Football",
          "status":fixture.get("status",{}).get("short","NS"),"home_score":teams.get("home",{}).get("winner"),
          "away_score":teams.get("away",{}).get("winner")})
    return out

def fetch_hockey():
    if not SPORTS_KEY: return []
    # API-Hockey. Endpoint returns scheduled games for the requested date.
    out=[]
    for day in (TODAY, TODAY+datetime.timedelta(days=1), TODAY+datetime.timedelta(days=2)):
        url=f"https://v1.hockey.api-sports.io/games?date={day.isoformat()}"
        try: data=get_json(url, {"x-apisports-key":SPORTS_KEY})
        except Exception as e:
            print("Hockey request failed:",e); continue
        for x in data.get("response",[]):
            teams=x.get("teams",{}); h=teams.get("home",{}).get("name"); a=teams.get("away",{}).get("name")
            if not h or not a: continue
            league=x.get("league",{}); game=x.get("game",{})
            out.append({"id":f"hockey-{game.get('id',x.get('id'))}","sport":"hockey","sport_label":"ХОККЕЙ",
              "competition":league.get("name","Хоккей"),"home":h,"away":a,"date":game.get("date",x.get("date")),
              "date_label":str(game.get("date",x.get("date","")))[:16].replace("T"," ")+" UTC",
              "source":"API-Hockey","status":game.get("status",{}).get("short","NS")})
        time.sleep(1)
    return out

def ai_prediction(match):
    if not GEMINI_KEY: return None
    # Ask for cautious analysis and forbid invented stats. No odds or guaranteed outcomes.
    prompt = (
      "Ты аналитик спортивных матчей. На основе ТОЛЬКО предоставленных данных создай осторожный "
      "предматчевый прогноз на русском. Если данных мало, прямо напиши это и выбери 'Недостаточно данных'. "
      "Не выдумывай форму, травмы, составы, личные встречи, коэффициенты или статистику. "
      "Это информационный прогноз, не гарантия. Верни строго JSON: "
      '{"prediction":"...", "reason":"...", "confidence": число от 1 до 99 или null}. '
      "Событие: "+json.dumps(match,ensure_ascii=False)
    )
    body={"contents":[{"parts":[{"text":prompt}]}],"generationConfig":{"temperature":0.2,"responseMimeType":"application/json"}}
    req=urllib.request.Request(
      "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
      data=json.dumps(body).encode(),headers={"Content-Type":"application/json","x-goog-api-key":GEMINI_KEY},method="POST")
    try:
        with urllib.request.urlopen(req,timeout=40) as r: res=json.loads(r.read().decode())
        txt=res["candidates"][0]["content"]["parts"][0]["text"]
        obj=json.loads(txt)
        return {"prediction":str(obj.get("prediction","Недостаточно данных"))[:180],
                "reason":str(obj.get("reason",""))[:600],
                "confidence":obj.get("confidence")}
    except Exception as e:
        print("Gemini failed:",e)
        return None

def main():
    matches=[]
    try: matches += fetch_football()
    except Exception as e: print("Football request failed:",e)
    try: matches += fetch_hockey()
    except Exception as e: print("Hockey request failed:",e)
    # stable de-duplication and one AI call per new fixture; repeated runs reuse old predictions
    old={}
    if OUT.exists():
        try: old={m["id"]:m for m in json.loads(OUT.read_text("utf-8")).get("matches",[])}
        except Exception: pass
    final=[]
    for m in matches:
        prev=old.get(m["id"])
        if prev and prev.get("prediction"):
            m.update({k:prev[k] for k in ("prediction","reason","confidence") if k in prev})
        else:
            ai=ai_prediction(m)
            if ai: m.update(ai)
            else:
                m.update({"prediction":"Анализ ожидает подключения ИИ","reason":"Добавьте бесплатный GEMINI_API_KEY в Secrets репозитория. До этого прогноз не публикуется как готовый.","confidence":None})
        final.append(m)
        time.sleep(1)
    final.sort(key=lambda x:x.get("date") or "")
    payload={"mode":"live" if final and SPORTS_KEY else "setup","updated_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "matches":final,"note":"Прогнозы носят информационный характер."}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(payload,ensure_ascii=False,indent=2),"utf-8")
    print(f"Saved {len(final)} fixtures")

if __name__=="__main__": main()
