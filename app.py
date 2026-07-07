import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="CineMatch AI",
    page_icon="🎬",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>

.main {
    background-color: #0e1117;
}

.hero {
    padding: 25px;
    border-radius: 20px;
    background: linear-gradient(135deg,#1f2937,#111827);
    text-align: center;
    margin-bottom: 20px;
}

.hero h1 {
    color: white;
    font-size: 48px;
}

.hero p {
    color: #d1d5db;
    font-size: 18px;
}

.movie-card {
    background-color: rgba(255,255,255,0.06);
    padding: 18px;
    border-radius: 15px;
    margin-bottom: 12px;
    border-left: 5px solid #ef4444;
    font-size: 18px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🎬 CineMatch AI</h1>
    <p>
        Discover movies tailored to your taste using
        Collaborative Filtering and Cosine Similarity
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
ratings = pd.read_csv(
    "u.data",
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

movies = pd.read_csv(
    "u.item",
    sep="|",
    encoding="latin-1",
    header=None,
    usecols=[0, 1],
    names=["movie_id", "title"]
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("🎯 About Project")

st.sidebar.info("""
Movie Recommendation System

Algorithm:
• Collaborative Filtering

Similarity:
• Cosine Similarity

Dataset:
• MovieLens 100K

Libraries:
• Pandas
• Scikit-Learn
• Streamlit
""")

# --------------------------------------------------
# METRICS
# --------------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("👥 Users", ratings["user_id"].nunique())

with col2:
    st.metric("🎥 Movies", ratings["movie_id"].nunique())

with col3:
    st.metric("⭐ Ratings", len(ratings))

st.divider()

# --------------------------------------------------
# USER MOVIE MATRIX
# --------------------------------------------------
user_movie_matrix = ratings.pivot_table(
    index="user_id",
    columns="movie_id",
    values="rating"
).fillna(0)

# --------------------------------------------------
# COSINE SIMILARITY
# --------------------------------------------------
user_similarity = cosine_similarity(user_movie_matrix)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

# --------------------------------------------------
# RECOMMENDATION FUNCTION
# --------------------------------------------------
def recommend_movies(user_id, n=5):

    similar_users = user_similarity_df[user_id]\
        .sort_values(ascending=False)[1:6]

    watched_movies = set(
        ratings[ratings["user_id"] == user_id]["movie_id"]
    )

    movie_scores = {}

    for sim_user in similar_users.index:

        similarity_score = similar_users[sim_user]

        sim_user_movies = ratings[
            ratings["user_id"] == sim_user
        ]

        for _, row in sim_user_movies.iterrows():

            movie_id = row["movie_id"]

            if movie_id not in watched_movies:

                movie_scores[movie_id] = (
                    movie_scores.get(movie_id, 0)
                    + similarity_score * row["rating"]
                )

    recommendations = sorted(
        movie_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:n]

    result = []

    for movie_id, _ in recommendations:

        movie_name = movies[
            movies["movie_id"] == movie_id
        ]["title"].values

        if len(movie_name):
            result.append(movie_name[0])

    return result

# --------------------------------------------------
# USER SELECTION
# --------------------------------------------------
st.subheader("🎯 Get Personalized Recommendations")

user_id = st.selectbox(
    "Select User ID",
    sorted(ratings["user_id"].unique())
)

# --------------------------------------------------
# BUTTON
# --------------------------------------------------
if st.button("🚀 Recommend Movies"):

    with st.spinner("Finding movies you'll love..."):

        recommendations = recommend_movies(user_id)

    st.success(
        f"Top 5 Recommendations for User {user_id}"
    )

    for i, movie in enumerate(recommendations, start=1):

        st.markdown(
            f"""
            <div class="movie-card">
                🎥 <b>{i}. {movie}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()

st.caption(
    "Built using Collaborative Filtering, Cosine Similarity, Pandas, Scikit-Learn and Streamlit"
)