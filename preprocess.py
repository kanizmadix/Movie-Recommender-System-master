import ast
import os
import re
from pathlib import Path

import pandas as pd
import requests
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

ps = PorterStemmer()
DATA_DIR = Path(__file__).resolve().parent / "Files"
DATA_FILENAMES = ("tmdb_5000_credits.csv", "tmdb_5000_movies.csv")


def get_genres(obj):
    lista = ast.literal_eval(obj)
    l1 = []
    for i in lista:
        l1.append(i['name'])
    return l1


def get_cast(obj):
    a = ast.literal_eval(obj)
    l_ = []
    len_ = len(a)
    for i in range(0, 10):
        if i < len_:
            l_.append(a[i]['name'])
    return l_


def get_crew(obj):
    l1 = []
    for i in ast.literal_eval(obj):
        if i['job'] == 'Director':
            l1.append(i['name'])
            break
    return l1


def display_titles(movies):
    """Keep distinct releases selectable even when the title and year match."""
    titles = movies["title"].copy()
    repeated = titles.duplicated(keep=False)
    years = movies["release_date"].astype(str).str[:4]
    titles.loc[repeated] += " (" + years[repeated] + ")"
    ambiguous = titles.duplicated(keep=False)
    titles.loc[ambiguous] += " · TMDB " + movies.loc[ambiguous, "movie_id"].astype(str)
    return titles


def read_csv_to_df():
    #  Reading both the csv files
    credit_ = pd.read_csv(DATA_DIR / DATA_FILENAMES[0])
    movies = pd.read_csv(DATA_DIR / DATA_FILENAMES[1])

    # Merging the dataframes
    movies = movies.merge(credit_, left_on='id', right_on='movie_id', suffixes=('', '_credits'))

    movies2 = movies[['movie_id', 'title', 'budget', 'overview', 'popularity', 'release_date', 'revenue', 'runtime',
                       'spoken_languages', 'status', 'vote_average', 'vote_count']]

    #  Extracting important and relevant features
    movies = movies[
        ['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew', 'production_companies', 'release_date']].dropna().reset_index(drop=True)

    movies["title"] = display_titles(movies)

    #  Applying functions to convert from list to only items.
    movies['genres'] = movies['genres'].apply(get_genres)
    movies['keywords'] = movies['keywords'].apply(get_genres)
    movies['top_cast'] = movies['cast'].apply(get_cast)
    movies['director'] = movies['crew'].apply(get_crew)
    movies['prduction_comp'] = movies['production_companies'].apply(get_genres)

    #  Removing spaces from between the lines
    movies['overview'] = movies['overview'].apply(lambda x: x.split())
    movies['genres'] = movies['genres'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['tcast'] = movies['top_cast'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['tcrew'] = movies['director'].apply(lambda x: [i.replace(" ", "") for i in x])
    movies['tprduction_comp'] = movies['prduction_comp'].apply(lambda x: [i.replace(" ", "") for i in x])

    # Creating a tags where we have all the words together for analysis
    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['tcast'] + movies['tcrew']

    #  Creating new dataframe for the analysis part only.
    new_df = movies[['movie_id', 'title', 'tags', 'genres', 'keywords', 'tcast', 'tcrew', 'tprduction_comp']].copy()

    # new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))
    new_df['genres'] = new_df['genres'].apply(lambda x: " ".join(x))
    # new_df['keywords'] = new_df['keywords'].apply(lambda x: " ".join(x))
    new_df['tcast'] = new_df['tcast'].apply(lambda x: " ".join(x))
    new_df['tprduction_comp'] = new_df['tprduction_comp'].apply(lambda x: " ".join(x))

    new_df['tcast'] = new_df['tcast'].apply(lambda x: x.lower())
    new_df['genres'] = new_df['genres'].apply(lambda x: x.lower())
    new_df['tprduction_comp'] = new_df['tprduction_comp'].apply(lambda x: x.lower())

    #  Applying stemming on tags and tags and keywords
    new_df['tags'] = new_df['tags'].apply(stemming_stopwords)
    new_df['keywords'] = new_df['keywords'].apply(stemming_stopwords)

    return movies, new_df, movies2


def stemming_stopwords(words):
    tokens = re.findall(r"[a-z]+", " ".join(words).lower())
    return " ".join(ps.stem(token) for token in tokens if len(token) > 2 and token not in ENGLISH_STOP_WORDS)


def fetch_tmdb(resource):
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        return {}
    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/{resource}",
            params={"api_key": key},
            timeout=4,
        )
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return {}


def fetch_posters(movie_id):
    path = fetch_tmdb(f"movie/{int(movie_id)}").get("poster_path")
    return f"https://image.tmdb.org/t/p/w780{path}" if path else None


def recommend(new_df, movie, feature, excluded_titles=()):
    matches = new_df.index[new_df["title"].eq(movie)]
    if matches.empty:
        return new_df.iloc[:0]
    if not new_df[feature].str.contains(r"\w", regex=True).any():
        return new_df.iloc[:0]
    vectorizer = CountVectorizer(max_features=5000, stop_words="english")
    try:
        vectors = vectorizer.fit_transform(new_df[feature])
    except ValueError as error:
        if "empty vocabulary" not in str(error):
            raise
        return new_df.iloc[:0]
    scores = cosine_similarity(vectors[new_df.index.get_loc(matches[0])], vectors).ravel()
    ranked = new_df.assign(similarity=scores)
    excluded = {*excluded_titles, movie}
    return (ranked.loc[(ranked.similarity > 0) & ~ranked.title.isin(excluded)]
            .sort_values("similarity", ascending=False, kind="stable")
            .drop_duplicates("title")
            .head(5))


def fetch_person_details(person_id):
    data = fetch_tmdb(f"person/{int(person_id)}")
    path = data.get("profile_path")
    photo = f"https://image.tmdb.org/t/p/w220_and_h330_face{path}" if path else None
    return photo, data.get("biography") or ""


def get_details(selected_movie_name, movies, movies2):
    movie = movies.loc[movies["title"].eq(selected_movie_name)].iloc[0]
    details = movies2.loc[movies2["movie_id"].eq(movie["movie_id"])].iloc[0]
    languages = ast.literal_eval(details["spoken_languages"])
    cast = ast.literal_eval(movie["cast"])
    return [
        fetch_posters(movie["movie_id"]), details["budget"], movie["genres"],
        details["overview"], details["release_date"], details["revenue"],
        details["runtime"], languages, details["vote_average"], details["vote_count"],
        details["movie_id"], movie["top_cast"], movie["director"],
        [language["name"] for language in languages], [person["id"] for person in cast],
    ]
