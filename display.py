import streamlit as st

from preprocess import read_csv_to_df


@st.cache_data
def load_movies(source_versions):
    """Use source_versions as the cache key for the two input files."""
    return read_csv_to_df()
