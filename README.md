# Movie Recommender System

A Streamlit app for finding similar films based on their plot, genres, keywords, cast and production companies. Results use cosine similarity over features from Wikidata and optionally TMDB 5000. Browse the catalogue or select a film to see its details.

## Run locally

1. Use Python 3.11 or 3.12. Create a virtual environment and install the dependencies.

   ```sh
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Optionally obtain the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) and put `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in `Files/`.
3. Start the app.

   ```sh
   python -m streamlit run main.py
   ```

Recommendation ranking and catalogue browsing work offline from the checked-in snapshot. Set `TMDB_API_KEY` in your environment to enable optional poster and cast enrichment from TMDB. The app builds recommendation features from the dataset at runtime.

## Daily catalogue

The [daily job](https://github.com/kanizmadix/Movie-Recommender-System-master/actions/workflows/catalogue.yml) checks the last 120 days at 02:37 UTC. Run it manually in Actions or use `python catalogue.py` locally. Pull main to update a local copy. The app reads the snapshot when it reruns. No paid service or API key is needed for updates.

The initial 2017–2026 snapshot and subsequent updates use [Wikidata structured data](https://www.wikidata.org/wiki/Wikidata:Licensing) (CC0). See `films.rq` for selection criteria. These are films with an English label, genre and director, a TMDB identifier, at least four sitelinks and a day-precision earliest listed date through today UTC. Coverage is selective. Dates may reflect festivals or provisional schedules. Older entries are retained, so withdrawals and older corrections can require manual review.

Wikidata matches use genre and director. Extra fields come from the optional CSVs, preferred on overlapping IDs. No ratings or cast are inferred. The job checks for incomplete results, runs the tests and ranking smoke check and pushes only changed catalogue data. Failed runs leave main untouched.

Run `python -m unittest discover -s tests` and `python metrics.py` for offline checks. For historical TMDB charts, install `requirements-analytics.txt` and run `python dv.py` with both CSVs.

The original TMDB 5000 CSVs are a historical snapshot. The app shows the available release years and film count. The optional API key adds imagery and cast details only. Films sharing a title are listed by release year, with the TMDB ID added when the year is also shared.
