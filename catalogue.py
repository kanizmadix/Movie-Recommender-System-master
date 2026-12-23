"""Build a deterministic local snapshot from Wikidata's public query service."""
import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SNAPSHOT = Path(__file__).with_name("catalogue.jsonl")
QUERY = Path(__file__).with_name("films.rq")
AGENT = "KanizmadixMovieCatalogue/1.0 (https://github.com/kanizmadix/Movie-Recommender-System-master)"


def fetch(start, end):
    query = QUERY.read_text().replace("START", start.isoformat()).replace("END", end.isoformat())
    with requests.Session() as session:
        retry = Retry(total=2, backoff_factor=4, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        response = session.get("https://query.wikidata.org/sparql",
                               params={"query": query, "format": "json"},
                               headers={"User-Agent": AGENT}, timeout=75)
        response.raise_for_status()
        return response.json()["results"]["bindings"]


def parse(rows, start, end):
    films = {}
    for raw in rows:
        r = {key: field["value"].strip() for key, field in raw.items()}
        day = date.fromisoformat(r["date"][:10])
        qid = r["film"].split("/")[-1]
        mid = int(r["tmdb"])
        genre = r["genreName"].removesuffix(" film")
        if not (mid > 0 and re.fullmatch(r"Q[1-9]\d*", qid) and start <= day < end
                and r["name"] and genre and r["directorName"]):
            raise ValueError("Invalid film metadata")
        film = films.setdefault(mid, dict(movie_id=mid, wikidata=qid, title=r["name"],
                                          release_date=day.isoformat(), genres=set(), directors=set()))
        if film["wikidata"] != qid:
            raise ValueError(f"Ambiguous TMDB identifier {mid}")
        film["genres"].add(genre)
        film["directors"].add(r["directorName"])
    for film in films.values():
        for field in ("genres", "directors"):
            film[field] = sorted(film[field])
    return films


def save(films, path):
    ordered = sorted(films.values(), key=lambda f: (f["release_date"], f["movie_id"]), reverse=True)
    if not ordered or len({f["wikidata"] for f in ordered}) != len(ordered):
        raise ValueError("Empty catalogue or duplicate Wikidata entries")
    data = "".join(json.dumps(f, sort_keys=True, ensure_ascii=False) + "\n" for f in ordered)
    if path.exists() and path.read_text(encoding="utf8") == data:
        return False
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)
    return True


def refresh(today, path=SNAPSHOT):
    start, end = today - timedelta(days=119), today + timedelta(days=1)
    existing = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    incoming = parse(fetch(start, end), start, end)
    recent = sum(f["release_date"] >= start.isoformat() for f in existing)
    if not incoming or len(incoming) < recent * 0.75:
        raise ValueError("Incomplete response, keeping previous snapshot")
    updated = {f["wikidata"] for f in incoming.values()}
    films = {f["movie_id"]: f for f in existing if f["wikidata"] not in updated}
    films.update(incoming)
    if len(films) < len(existing):
        raise ValueError("Conflicting identifiers, keeping previous snapshot")
    changed = save(films, path)
    print(f"{len(incoming)} recent films checked, {len(films)} total, changed={changed}")


if __name__ == "__main__":
    refresh(datetime.now(timezone.utc).date())
