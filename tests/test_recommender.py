import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import preprocess

APP = Path(__file__).resolve().parents[1] / "main.py"


def write_catalog(directory):
    films = [
        (1, "Sky Mission", "Space pilots explore the galaxy", "Science Fiction"),
        (2, "Star Mission", "Space pilots explore another world", "Science Fiction"),
        (3, "Summer Kitchen", "A chef opens a restaurant", "Drama"),
    ]
    movies = [
        {
            "id": movie_id, "title": title, "budget": 0, "overview": overview,
            "popularity": 1, "release_date": "2023-01-01", "revenue": 0,
            "runtime": 90, "spoken_languages": '[{"name":"English"}]',
            "status": "Released", "vote_average": 7, "vote_count": 10,
            "genres": repr([{"name": genre}]), "keywords": "[]",
            "production_companies": "[]",
        }
        for movie_id, title, overview, genre in films
    ]
    credits = [
        {"movie_id": movie_id, "title": title + " (alternate)", "cast": "[]", "crew": "[]"}
        for movie_id, title, _, _ in films
    ]
    pd.DataFrame(movies).to_csv(directory / "tmdb_5000_movies.csv", index=False)
    pd.DataFrame(credits).to_csv(directory / "tmdb_5000_credits.csv", index=False)


@patch.object(preprocess, "SNAPSHOT", APP.with_name("absent.jsonl"))
class RecommenderTests(unittest.TestCase):
    def test_catalog_joins_by_id_and_ranks_with_no_api_key(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            write_catalog(path)
            with patch.object(preprocess, "DATA_DIR", path), patch.dict("os.environ", {"TMDB_API_KEY": ""}):
                movies, features, details = preprocess.read_csv_to_df()
                ranked = preprocess.recommend(features, "Sky Mission", "tags")
                self.assertEqual(ranked.title.tolist(), ["Star Mission"])
                self.assertTrue(preprocess.recommend(features, "Sky Mission", "keywords").empty)
                self.assertIsNone(preprocess.get_details("Sky Mission", movies, details)[0])

    def test_two_releases_resolve_to_distinct_details_and_rankings(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            write_catalog(path)
            csv = path / "tmdb_5000_movies.csv"
            films = pd.read_csv(csv)
            films.loc[2, ["title", "release_date"]] = ["Sky Mission", "1980-03-10"]
            films.to_csv(csv, index=False)
            with patch.object(preprocess, "DATA_DIR", path), patch.dict("os.environ", {"TMDB_API_KEY": ""}):
                movies, features, details = preprocess.read_csv_to_df()
                self.assertEqual(features.title.tolist(), ["Sky Mission (2023)", "Star Mission", "Sky Mission (1980)"])
                for label, expected in [("Sky Mission (1980)", 3), ("Sky Mission (2023)", 1)]:
                    self.assertEqual(preprocess.get_details(label, movies, details)[10], expected)
                self.assertTrue(preprocess.recommend(features, "Sky Mission (1980)", "genres").empty)
                ranked = preprocess.recommend(features, "Sky Mission (2023)", "genres")
                self.assertEqual(ranked.title.tolist(), ["Star Mission"])

    def test_same_year_remakes_have_distinct_labels(self):
        films = pd.DataFrame({"title": ["Film", "Film"], "release_date": ["2001-01-02", "2001-12-04"],
                              "movie_id": [19, 27]})
        self.assertEqual(preprocess.display_titles(films).tolist(),
                         ["Film (2001) · TMDB 19", "Film (2001) · TMDB 27"])

    def test_missing_data_is_reported_in_app(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(preprocess, "DATA_DIR", Path(temporary)):
                app = AppTest.from_file(APP).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("TMDB 5000", app.error[0].value)

    def test_app_recommends_from_a_small_catalog(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            write_catalog(path)
            with patch.object(preprocess, "DATA_DIR", path), patch.dict("os.environ", {"TMDB_API_KEY": ""}):
                app = AppTest.from_file(APP).run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(app.selectbox[0].value, "Sky Mission")
                app.button[0].click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertTrue(any(item.value == "Star Mission" for item in app.markdown))
