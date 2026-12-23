# Movie Recommender System

A Streamlit app for finding similar films based on their plot, genres, keywords, cast and production companies. Results use cosine similarity over features from the TMDB 5000 dataset. Browse the catalogue or select a film to see its details.

## Run locally

1. Use Python 3.11 or 3.12. Create a virtual environment and install the dependencies.

   ```sh
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Obtain the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) and put `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in `Files/`.
3. Start the app.

   ```sh
   python -m streamlit run main.py
   ```

Recommendation ranking and catalogue browsing work from the CSVs. Set `TMDB_API_KEY` in your environment to enable optional poster and cast enrichment from TMDB. The app builds recommendation features from the dataset at runtime.

The exploratory analyses in `dv.py` and `metrics.py` are separate from the Streamlit app.

The original TMDB 5000 CSVs are a historical snapshot. The app shows the available release years and film count. The optional API key adds imagery and cast details only. Films sharing a title are listed by release year, with the TMDB ID added when the year is also shared.
