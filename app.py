import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sentence_transformers import SentenceTransformer

from src.lexical_similarity import calculate_pair_lexical_similarity
from src.semantic_similarity import (
    calculate_pair_semantic_similarity,
    MODEL_NAME
)


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="WordScope | NLP Similarity Explorer",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #0E1525;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 30px;
        border-radius: 15px;
        background: linear-gradient(120deg, #142B4A, #183D65);
        border: 1px solid #28527A;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: #FFFFFF;
        font-size: 42px;
        margin-bottom: 5px;
    }

    .hero p {
        color: #C8D9EA;
        font-size: 17px;
    }

    .result-card {
        padding: 22px;
        border-radius: 12px;
        background-color: #172438;
        border: 1px solid #29415F;
        text-align: center;
    }

    .result-card h3 {
        color: #AFC8E3;
        font-size: 17px;
    }

    .result-card h1 {
        color: #FFFFFF;
        font-size: 38px;
    }

    .small-note {
        color: #A9B8CA;
        font-size: 13px;
    }

    div[data-testid="stMetric"] {
        background-color: #172438;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #29415F;
    }

    h2, h3 {
        color: #DCEBFA;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL AND DATA CACHING
# --------------------------------------------------

@st.cache_resource
def load_semantic_model():
    return SentenceTransformer(MODEL_NAME)


@st.cache_data
def load_dataset():
    path = BASE_DIR / "data" / "sentence_pairs.csv"
    return pd.read_csv(path)


@st.cache_data
def load_similarity_results():
    path = BASE_DIR / "results" / "similarity_scores.csv"
    return pd.read_csv(path)


@st.cache_data
def load_category_summary():
    path = BASE_DIR / "results" / "category_summary.csv"
    return pd.read_csv(path)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>WORDScope</h1>
    <p>Beyond Words. Discovering Meaning.</p>
    <p>
        Explore the difference between lexical similarity
        and semantic understanding using NLP.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("WORDScope")
st.sidebar.caption("NLP Similarity Explorer")

page = st.sidebar.radio(
    "Navigation",
    [
        "Similarity Analyzer",
        "Dataset Explorer",
        "Research Insights",
        "About WordScope"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Technology")
st.sidebar.write("Python")
st.sidebar.write("TF-IDF")
st.sidebar.write("Sentence Transformers")
st.sidebar.write("Scikit-learn")
st.sidebar.write("Streamlit")

st.sidebar.divider()

st.sidebar.caption("Developed by Asfand Amjad")


# --------------------------------------------------
# SIMILARITY ANALYZER
# --------------------------------------------------

if page == "Similarity Analyzer":

    st.header("Sentence Similarity Analyzer")

    st.write(
        "Enter two sentences and compare how lexical and "
        "semantic NLP models understand their relationship."
    )

    col1, col2 = st.columns(2)

    with col1:
        sentence_1 = st.text_area(
            "Sentence 1",
            placeholder="Example: I love machine learning.",
            height=150
        )

    with col2:
        sentence_2 = st.text_area(
            "Sentence 2",
            placeholder="Example: I enjoy learning about AI.",
            height=150
        )

    analyze = st.button(
        "Analyze Similarity",
        type="primary",
        use_container_width=True
    )

    if analyze:

        if not sentence_1.strip() or not sentence_2.strip():

            st.warning("Please enter both sentences before analysis.")

        else:

            try:
                with st.spinner("Analyzing sentence similarity..."):

                    lexical_score = calculate_pair_lexical_similarity(
                        sentence_1,
                        sentence_2
                    )

                    model = load_semantic_model()

                    semantic_score = calculate_pair_semantic_similarity(
                        sentence_1,
                        sentence_2,
                        model
                    )

                st.success("Analysis completed successfully!")

                st.subheader("Similarity Results")

                result_col1, result_col2 = st.columns(2)

                with result_col1:
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <h3>Lexical Similarity</h3>
                            <h1>{lexical_score:.4f}</h1>
                            <p>TF-IDF + Cosine Similarity</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with result_col2:
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <h3>Semantic Similarity</h3>
                            <h1>{semantic_score:.4f}</h1>
                            <p>Sentence Transformer</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.divider()

                st.subheader("Visual Comparison")

                chart_data = pd.DataFrame({
                    "Model": [
                        "Lexical Similarity",
                        "Semantic Similarity"
                    ],
                    "Score": [
                        lexical_score,
                        semantic_score
                    ]
                })

                st.bar_chart(
                    chart_data,
                    x="Model",
                    y="Score"
                )

                difference = semantic_score - lexical_score

                st.metric(
                    "Semantic minus Lexical Score",
                    f"{difference:+.4f}"
                )

                st.subheader("Model Interpretation")

                if semantic_score > lexical_score:
                    st.info(
                        "The semantic model produced a higher similarity "
                        "score. This may indicate that the sentences share "
                        "meaning beyond their exact word overlap."
                    )

                elif lexical_score > semantic_score:
                    st.info(
                        "The lexical model produced a higher similarity "
                        "score, indicating stronger vocabulary overlap "
                        "relative to the semantic score."
                    )

                else:
                    st.info(
                        "Both approaches produced the same similarity score."
                    )

                st.caption(
                    "Note: Cosine similarity scores are not probabilities "
                    "or classification accuracy. Interpret them in the "
                    "context of the model and comparison method."
                )

            except ValueError as error:
                st.error(f"Unable to analyze these sentences: {error}")

            except Exception as error:
                st.error(f"An unexpected error occurred: {error}")


# --------------------------------------------------
# DATASET EXPLORER
# --------------------------------------------------

elif page == "Dataset Explorer":

    st.header("Dataset Explorer")

    try:
        dataset = load_dataset()

        total_pairs = len(dataset)
        total_categories = dataset["category"].nunique()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Sentence Pairs", total_pairs)
        col2.metric("Categories", total_categories)
        col3.metric("Missing Values", int(dataset.isnull().sum().sum()))

        st.divider()

        st.subheader("Explore Sentence Pairs")

        selected_category = st.selectbox(
            "Filter by Category",
            ["All Categories"] + sorted(
                dataset["category"].unique().tolist()
            )
        )

        if selected_category == "All Categories":
            filtered_data = dataset
        else:
            filtered_data = dataset[
                dataset["category"] == selected_category
            ]

        st.dataframe(
            filtered_data,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Category Distribution")

        category_counts = (
            dataset["category"]
            .value_counts()
            .rename_axis("Category")
            .reset_index(name="Number of Pairs")
        )

        st.bar_chart(
            category_counts,
            x="Category",
            y="Number of Pairs"
        )

    except FileNotFoundError:
        st.error("Dataset file was not found in the data directory.")

    except Exception as error:
        st.error(f"Unable to load dataset: {error}")


# --------------------------------------------------
# RESEARCH INSIGHTS
# --------------------------------------------------

elif page == "Research Insights":

    st.header("Research Insights")

    st.write(
        "Explore the experimental results from the WordScope "
        "sentence similarity research."
    )

    try:
        summary = load_category_summary()
        results = load_similarity_results()

        st.subheader("Average Similarity by Category")

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Lexical vs Semantic Comparison")

        chart_columns = [
            column for column in [
                "category",
                "lexical_similarity",
                "semantic_similarity"
            ]
            if column in summary.columns
        ]

        if len(chart_columns) == 3:

            chart_summary = summary[chart_columns].set_index("category")

            st.bar_chart(chart_summary)

        st.subheader("Individual Sentence Pair Results")

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "These results are based on the project's 30-pair "
            "exploratory dataset. They should not be treated as "
            "general model performance benchmarks."
        )

    except FileNotFoundError:
        st.error(
            "Research result files were not found. "
            "Run src/comparison.py first."
        )

    except Exception as error:
        st.error(f"Unable to display research insights: {error}")


# --------------------------------------------------
# ABOUT WORDSCOPE
# --------------------------------------------------

elif page == "About WordScope":

    st.header("About WordScope")

    st.markdown("""
    **WordScope** is an exploratory Natural Language Processing
    project that investigates how machines identify similarity
    between sentences.

    ### Research Question

    Can machines recognize similar meanings when sentences
    use different words?

    ### Two Approaches

    **1. Lexical Similarity**

    - TF-IDF vectorization
    - Cosine similarity
    - Measures vocabulary overlap

    **2. Semantic Similarity**

    - Sentence Transformer
    - all-MiniLM-L6-v2
    - 384-dimensional sentence embeddings
    - Cosine similarity

    ### Dataset

    The experimental dataset contains 30 manually labelled
    sentence pairs across three categories:

    - Similar wording
    - Similar meaning with different wording
    - Different meaning

    ### Important Limitation

    This is a small exploratory experiment. Similarity scores
    are not probabilities, and the dataset is not large enough
    to establish universal conclusions about NLP models.

    ### Developer

    Asfand Amjad

    GitHub: [AsfandAmjad1](https://github.com/AsfandAmjad1/WordScope)
    """)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "WORDScope | Beyond Words. Discovering Meaning. | "
    "An Exploratory NLP Research Project"
)

