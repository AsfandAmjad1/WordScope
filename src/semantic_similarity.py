import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def calculate_semantic_similarity(data):
    """
    Calculate semantic similarity using Sentence Transformer
    embeddings and cosine similarity.
    """

    required_columns = ["sentence_1", "sentence_2", "category"]

    if not all(column in data.columns for column in required_columns):
        raise ValueError("Dataset is missing required columns.")

    # Load pretrained sentence embedding model.
    model = SentenceTransformer(MODEL_NAME)

    # Generate embeddings for both sentence columns.
    sentences_1 = data["sentence_1"].tolist()
    sentences_2 = data["sentence_2"].tolist()

    embeddings_1 = model.encode(
        sentences_1,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings_2 = model.encode(
        sentences_2,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    results = []

    # Calculate cosine similarity for each sentence pair.
    for index in range(len(data)):

        score = cosine_similarity(
            embeddings_1[index].reshape(1, -1),
            embeddings_2[index].reshape(1, -1)
        )[0][0]

        results.append({
            "sentence_1": sentences_1[index],
            "sentence_2": sentences_2[index],
            "category": data.iloc[index]["category"],
            "semantic_similarity": round(float(score), 4)
        })

    return pd.DataFrame(results)


if __name__ == "__main__":

    dataset = pd.read_csv("data/sentence_pairs.csv")

    results = calculate_semantic_similarity(dataset)

    print("\nWORDScope - SEMANTIC SIMILARITY ENGINE")
    print("=" * 50)

    print("Total sentence pairs:", len(results))
    print("Embedding dimensions: 384")

    print("\nFirst 5 Results:")
    print(results.head().to_string(index=False))

    print("\nAverage Similarity by Category:")
    print(
        results.groupby("category")["semantic_similarity"]
        .mean()
        .round(4)
    )

def calculate_pair_semantic_similarity(sentence_1, sentence_2, model):
    """
    Calculate semantic similarity between two user-provided sentences
    using Sentence Transformer embeddings and cosine similarity.
    """

    if not sentence_1.strip() or not sentence_2.strip():
        raise ValueError("Both sentences must contain text.")

    embeddings = model.encode(
        [sentence_1, sentence_2],
        convert_to_numpy=True
    )

    score = cosine_similarity(
        embeddings[0].reshape(1, -1),
        embeddings[1].reshape(1, -1)
    )[0][0]

    return round(float(score), 4)

