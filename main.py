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
            f"TMDB 5000 · {len(new_df):,} films · {years.min()}–{years.max()} "
            "· Recommendations use the local catalogue."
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
                st.subheader(label)
                if movies_for_feature.empty:
                    st.caption("No additional matches for this category.")
                    continue
                for column, movie in zip(st.columns(len(movies_for_feature)), movies_for_feature.itertuples()):
                    with column:
                        st.write(movie.title)
                        poster = preprocess.fetch_posters(movie.movie_id)
                        if poster:
                            st.image(poster)
                        shown.add(movie.title)

    def display_movie_details():

        titles = new_df["title"].unique().tolist()
        previous = st.session_state.selected_movie_name
        selected_movie_name = st.selectbox(
            "Select a film", titles, index=titles.index(previous) if previous in titles else 0
        )
        info = preprocess.get_details(selected_movie_name, movies, movies2)

        with st.container():
            image_col, text_col = st.columns((1, 2))
            with image_col:
                st.text('\n')
                if info[0]:
                    st.image(info[0])

            with text_col:
                st.text('\n')
                st.text('\n')
                st.title(selected_movie_name)
                st.text('\n')
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.text("Rating")
                    st.write(info[8])
                with col2:
                    st.text("No. of ratings")
                    st.write(info[9])
                with col3:
                    st.text("Runtime")
                    st.write(info[6])

                st.text('\n')
                st.write("Overview")
                st.write(info[3])
                st.text('\n')
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.text("Release Date")
                    st.text(info[4])
                with col2:
                    st.text("Budget")
                    st.text(info[1])
                with col3:
                    st.text("Revenue")
                    st.text(info[5])

                st.text('\n')
                col1, col2, col3 = st.columns(3)
                with col1:
                    str = ""
                    st.text("Genres")
                    for i in info[2]:
                        str = str + i + " . "
                    st.write(str)

                with col2:
                    str = ""
                    st.text("Available in")
                    for i in info[13]:
                        str = str + i + " . "
                    st.write(str)
                with col3:
                    st.text("Directed by")
                    st.text(", ".join(info[12]) or "Unavailable")
                st.text('\n')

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
                    poster = preprocess.fetch_posters(movie.movie_id)
                    if poster:
                        st.image(poster)

    paths = [preprocess.DATA_DIR / name for name in preprocess.DATA_FILENAMES]
    if missing := [path.name for path in paths if not path.is_file()]:
        st.error("Add the TMDB 5000 dataset to the Files directory before starting.")
        st.write("Missing: " + ", ".join(missing))
        st.stop()
    movies, new_df, movies2 = load_movies(tuple(path.stat().st_mtime_ns for path in paths))
    if new_df.empty:
        st.info("The dataset contains no matching movies with complete metadata.")
        st.stop()
    initial_options()


if __name__ == "__main__":
    main()
