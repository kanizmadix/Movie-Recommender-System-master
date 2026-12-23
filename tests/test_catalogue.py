import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import catalogue
import preprocess


def row(mid, day="2026-01-20", genre="drama film"):
    fields = dict(film=f"http://www.wikidata.org/entity/Q{mid}", tmdb=str(mid),
                  date=day, name=f"Film {mid}", genreName=genre, directorName="Jane Doe")
    return {k: {"value": v} for k, v in fields.items()}


class CatalogueTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "catalogue.jsonl"
        self.path.touch()
        self.today = date(2026, 1, 21)
        self.rows = [row(1), row(2), row(1, genre="action film")]
        self.update(self.rows)

    def update(self, rows):
        with patch.object(catalogue, "fetch", return_value=rows):
            catalogue.refresh(self.today, self.path)

    def test_order_idempotence_and_corrections(self):
        original = self.path.read_bytes()
        self.update(self.rows[::-1])
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(json.loads(self.path.read_text().splitlines()[1])["genres"], ["action", "drama"])
        self.update([row(1), row(2), row(3, "2026-01-21")])
        self.assertEqual(len(self.path.read_text().splitlines()), 3)
        self.assertEqual(json.loads(self.path.read_text().splitlines()[0])["movie_id"], 3)

    def test_reject_bad_responses(self):
        original = self.path.read_bytes()
        for rows in ([], [row(1)], [{}], [row(1), row(2, "2026-01-22")], [row(0)]):
            with self.assertRaises((KeyError, ValueError)):
                self.update(rows)
            self.assertEqual(self.path.read_bytes(), original)
        with patch.object(catalogue, "fetch", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            catalogue.refresh(self.today, self.path)
        self.assertEqual(self.path.read_bytes(), original)

    def test_standalone_app(self):
        with patch.object(preprocess, "DATA_DIR", self.path.parent), patch.object(
            preprocess, "SNAPSHOT", self.path
        ), patch.dict("os.environ", {"TMDB_API_KEY": ""}):
            app = AppTest.from_file(self.path_for_app()).run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any(item.value == "Film 1" for item in app.markdown))
            movies, _, details = preprocess.read_csv_to_df()
            self.assertEqual(preprocess.get_details("Film 1", movies, details)[12], ["Jane Doe"])

    @staticmethod
    def path_for_app():
        return Path(preprocess.__file__).with_name("main.py")
