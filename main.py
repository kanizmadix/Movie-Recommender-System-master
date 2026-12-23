import streamlit as st
import streamlit_option_menu
import preprocess
from display import load_movies

# Setting the wide mode as default
st.set_page_config(layout="wide")

if 'selected_movie_name' not in st.session_state:
    st.session_state['selected_movie_name'] = ""

if 'user_menu' not in st.session_state:
    st.session_state['user_menu'] = ""


def main():
    def initial_options():
        # To display menu
        st.session_state.user_menu = streamlit_option_menu.option_menu(
            menu_title='What are you looking for? 👀',
            options=['Recommend me a similar movie', 'Describe me a movie', 'Check all Movies'],
            icons=['film', 'film', 'film'],
            menu_icon='list',
            orientation="horizontal",
        )

        if st.session_state.user_menu == 'Recommend me a similar movie':
            recommend_display()

        elif st.session_state.user_menu == 'Describe me a movie':
            display_movie_details()

        elif st.session_state.user_menu == 'Check all Movies':
            paging_movies()

    def recommend_display():

        st.title('Movie Recommender System')
        years = movies["release_date"].str[:4]
        st.caption(
            f"Local catalogue · {len(new_df):,} films · {years.min()}–{years.max()} "
            "· Newest listed dates first. Wikidata dates may change."
        )

        selected_movie_name = st.selectbox(
            'Select a Movie...', new_df['title'].values
        )

        rec_button = st.button('Recommend')
        if rec_button:
            st.session_state.selected_movie_name = selected_movie_name
            shown = set()
            for feature, label in (
                ("tags", "Overall"),
                ("genres", "Genres"),
                ("tprduction_comp", "Production companies"),
                ("keywords", "Keywords"),
                ("tcast", "Cast"),
            ):
                movies_for_feature = preprocess.recommend(new_df, selected_movie_name, feature, shown)
                if movies_for_feature.empty:
                    continue
                st.subheader(label)
                for column, movie in zip(st.columns(len(movies_for_feature)), movies_for_feature.itertuples()):
                    with column:
                        st.write(movie.title)
                        poster = preprocess.fetch_posters(movie.movie_id)
                        if poster:
                            st.image(poster)
                        shown.add(movie.title)

            if not shown:
                st.info("No matching films yet. Try another title.")

    def display_movie_details():

        titles = new_df["title"].unique().tolist()
        previous = st.session_state.selected_movie_name
        selected_movie_name = st.selectbox(
            "Select a film", titles, index=titles.index(previous) if previous in titles else 0
        )
        info = preprocess.get_details(selected_movie_name, movies, movies2)

        st.title(selected_movie_name)
        if info[0]:
            st.image(info[0], width=240)
        st.write("Listed release date", info[4])
        st.write("Genres", ", ".join(info[2]) or "Unavailable")
        st.write("Directed by", ", ".join(info[12]) or "Unavailable")
        source = movies.loc[movies.movie_id.eq(info[10]), "wikidata"].iloc[0]
        if isinstance(source, str):
            st.link_button("View film on Wikidata", f"https://www.wikidata.org/wiki/{source}")
            st.caption("Matches use genres and directors. Listed dates can include festival or planned releases.")
            return
        st.write(info[3])
        st.write("Available in", ", ".join(info[13]) or "Unavailable")
        for label, index in [("Rating", 8), ("No. of ratings", 9), ("Runtime", 6),
                             ("Budget", 1), ("Revenue", 5)]:
            st.write(label, info[index])
        if not info[11]:
            return
        st.header("Cast")
        for column, (person, person_id) in zip(st.columns(5), zip(info[11][:5], info[14][:5])):
            with column:
                st.write(person)
                photo, bio = preprocess.fetch_person_details(person_id)
                if photo:
                    st.image(photo)
                if bio:
                    with st.expander("Biography"):
                        st.write(bio)

    def paging_movies():
        pages = (len(movies) + 9) // 10
        page = st.number_input("Page", min_value=1, max_value=pages, value=1, step=1)
        start = (page - 1) * 10
        for row_start in (start, start + 5):
            for column, movie in zip(st.columns(5), movies.iloc[row_start:min(row_start + 5, start + 10)].itertuples()):
                with column:
                    st.write(movie.title)
                    st.caption(movie.release_date)
                    poster = preprocess.fetch_posters(movie.movie_id)
                    if poster:
                        st.image(poster)

    paths = [preprocess.DATA_DIR / name for name in preprocess.DATA_FILENAMES]
    paths.append(preprocess.SNAPSHOT)
    missing = [path.name for path in paths if not path.is_file()]
    if not preprocess.SNAPSHOT.is_file() and len(missing) > 1:
        st.error("Restore catalogue.jsonl or add the TMDB 5000 dataset to the Files directory before starting.")
        st.write("Missing: " + ", ".join(missing))
        st.stop()
    movies, new_df, movies2 = load_movies(tuple((str(path), path.stat().st_mtime_ns) for path in paths if path.is_file()))
    if new_df.empty:
        st.info("The dataset contains no matching movies with complete metadata.")
        st.stop()
    initial_options()


if __name__ == "__main__":
    main()
