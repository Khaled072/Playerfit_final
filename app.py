import streamlit as st
import pandas as pd

from src.gmm_recommend import (
    get_gmm_recommendations,
)

from src.kmeans_recommend import (
    get_kmeans_recommendations,
)

from src.knn import (
    get_knn_recommendations,
)


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="PlayerFit",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------
# Custom styling
# -----------------------------

st.markdown(
    """
    <style>
    .main {
        background-color: #0B1220;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .player-card {
        background-color: #111B2E;
        padding: 1.25rem;
        border-radius: 14px;
        border: 1px solid #24324A;
        margin-bottom: 1rem;
    }

    .recommendation-card {
        background-color: #111B2E;
        padding: 1.25rem;
        border-radius: 14px;
        border: 1px solid #24324A;
        min-height: 220px;
    }

    .muted {
        color: #91A0B5;
    }

    .accent {
        color: #36D399;
    }

    h1, h2, h3 {
        color: #F5F7FA;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------
# Sidebar
# -----------------------------

with st.sidebar:
    st.markdown("## ⚽ PlayerFit")
    st.caption("Football player replacement intelligence")

    st.divider()

    model = st.selectbox(
        "Recommendation model",
        ["K-Means", "KNN", "GMM"],
    )


# -----------------------------
# Main header
# -----------------------------

st.title("PlayerFit Scout Console")
st.markdown(
    '<p class="muted">Find statistically similar football player replacements.</p>',
    unsafe_allow_html=True,
)


# -----------------------------
# Player selection section
# -----------------------------

st.markdown("## Find a replacement")


@st.cache_data
def load_player_names():
    players_df = pd.read_csv(
        "data/players_combined_corrected.csv"
    )

    player_names = (
        players_df["Player"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    return ["Select a player"] + player_names


@st.cache_data
def load_players():
    players_df = pd.read_csv(
        "data/players_combined_corrected.csv"
    )

    players_df["Player"] = (
        players_df["Player"]
        .astype(str)
        .str.strip()
    )

    return players_df


players_df = load_players()

player_names = (
    players_df["Player"]
    .dropna()
    .drop_duplicates()
    .sort_values()
    .tolist()
)

player_names = ["Select a player"] + player_names

selected_player = st.selectbox(
    "Target player",
    player_names,
)

col1, col2 = st.columns([1, 5])

with col1:
    find_button = st.button(
        "Find replacements",
        type="primary",
        use_container_width=True,
    )


# -----------------------------
# Placeholder target player
# -----------------------------

if selected_player != "Select a player":

    st.markdown("## Selected player")

    selected_rows = players_df[
        players_df["Player"] == selected_player
    ]

    target_player = selected_rows.iloc[0]

    target_position = target_player.get("Pos", "—")
    target_minutes = target_player.get("Min", "—")
    target_squad = target_player.get("Squad", "—")

    target_col1, target_col2, target_col3, target_col4 = st.columns(4)

    with target_col1:
        st.metric("Player", selected_player)

    with target_col2:
        st.metric("Position", target_position)

    with target_col3:
        st.metric("Minutes", target_minutes)

    with target_col4:
        st.metric("Squad", target_squad)

    st.divider()

    st.markdown("## Top replacement options")


if find_button:
    try:

        # -----------------------------
        # Select recommendation model
        # -----------------------------

        if model == "GMM":
            target_player, recommendations = (
                get_gmm_recommendations(
                    selected_player
                )
            )

        elif model == "K-Means":
            target_player, recommendations = (
                get_kmeans_recommendations(
                    selected_player
                )
            )

        elif model == "KNN":
            target_player, recommendations = (
                get_knn_recommendations(
                    selected_player
                )
            )


        # -----------------------------
        # Display recommendations
        # -----------------------------

        st.markdown(
            f"## Top {model} replacement options"
        )

        recommendation_col1, recommendation_col2, recommendation_col3 = (
            st.columns(3)
        )

        recommendation_columns = [
            recommendation_col1,
            recommendation_col2,
            recommendation_col3,
        ]

        for column, (_, recommendation) in zip(
            recommendation_columns,
            recommendations.iterrows(),
        ):
            with column:
                player_name = recommendation["Player"]
                player_position = recommendation["Pos"]
                player_squad = recommendation["Squad"]
                player_distance = recommendation["Distance"]


                # -----------------------------
                # Model-specific information
                # -----------------------------

                if model == "GMM":
                    model_detail = (
                        f"<strong>GMM group:</strong> "
                        f"{recommendation['GMM_Cluster']}"
                    )

                elif model == "K-Means":
                    model_detail = (
                        f"<strong>K-Means cluster:</strong> "
                        f"{recommendation['Cluster']}"
                    )

                else:
                    model_detail = (
                        "<strong>Method:</strong> "
                        "K-Nearest Neighbors"
                    )


                st.markdown(
                    f"""
                    <div class="recommendation-card">
                        <h3>{player_name}</h3>
                        <p class="muted">
                            {player_squad}
                        </p>
                        <hr>
                        <p>
                            <strong>Position:</strong>
                            {player_position}
                        </p>
                        <p>
                            <strong>Statistical distance:</strong>
                            {player_distance:.3f}
                        </p>
                        <p>
                            {model_detail}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.caption(
            "Lower statistical distance means the player profile is more similar."
        )

    except ValueError as error:
        st.error(str(error))


