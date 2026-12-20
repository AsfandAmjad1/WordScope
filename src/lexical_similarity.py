import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def calculate_lexical_similarity(data):
    """
    Calculate lexical similarity for sentence pairs using TF-IDF
    and cosine similarity.
    """

    required_columns = ["sentence_1", "sentence_2", "category"]

    if not all(column in data.columns for column in required_columns):
        raise ValueError("Dataset is missing required columns.")

    # Combine all sentences to create one common vocabulary.
    all_sentences = (
        data["sentence_1"].tolist()
        + data["sentence_2"].tolist()
    )

    # Convert sentences into TF-IDF vectors.
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_sentences)

    # Compare corresponding sentence pairs.
    results = []

    total_pairs = len(data)

    for index in range(total_pairs):
        vector_a = tfidf_matrix[index]
        vector_b = tfidf_matrix[index + total_pairs]

        score = cosine_similarity(vector_a, vector_b)[0][0]

        results.append({
            "sentence_1": data.iloc[index]["sentence_1"],
            "sentence_2": data.iloc[index]["sentence_2"],
            "category": data.iloc[index]["category"],
            "lexical_similarity": round(float(score), 4)
        })

    return pd.DataFrame(results), vectorizer


if __name__ == "__main__":

    dataset = pd.read_csv("data/sentence_pairs.csv")

    results, vectorizer = calculate_lexical_similarity(dataset)

    print("WORDScope - LEXICAL SIMILARITY ENGINE")
    print("=" * 50)

    print("Total sentence pairs:", len(results))
    print("Vocabulary size:", len(vectorizer.get_feature_names_out()))

    print("\nFirst 5 Results:")
    print(results.head().to_string(index=False))

    print("\nAverage Similarity by Category:")
    print(
        results.groupby("category")["lexical_similarity"]
        .mean()
        .round(4)
    )
