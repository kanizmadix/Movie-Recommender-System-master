"""Offline catalogue integrity and ranking smoke checks, not an accuracy score."""
from preprocess import read_csv_to_df, recommend


def check():
    movies, features, _ = read_csv_to_df()
    assert movies.title.is_unique and movies.movie_id.is_unique
    print(len(movies), "films, latest listed date", movies.release_date.max())
    for title in features.title.iloc[[0, len(features) // 2, -1]]:
        ranked = recommend(features, title, "tags")
        assert title not in set(ranked.title) and ranked.title.is_unique
        assert ranked.similarity.is_monotonic_decreasing and len(ranked)
        print(title, "→", ", ".join(ranked.title))


if __name__ == "__main__":
    check()
