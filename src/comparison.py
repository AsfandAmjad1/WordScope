import pandas as pd

from lexical_similarity import calculate_lexical_similarity
from semantic_similarity import calculate_semantic_similarity


def run_comparison():

    dataset = pd.read_csv("data/sentence_pairs.csv")

    print("Running TF-IDF engine...")
    lexical_results, _ = calculate_lexical_similarity(dataset)

    print("\nRunning Semantic engine...")
    semantic_results = calculate_semantic_similarity(dataset)

    # Merge results using the original sentence pairs.
    comparison = pd.merge(
        lexical_results,
        semantic_results,
        on=["sentence_1", "sentence_2", "category"],
        how="inner"
    )

    if len(comparison) != len(dataset):
        raise ValueError("Comparison results do not match dataset size.")

    # Calculate category-wise average scores.
    summary = comparison.groupby("category")[
        ["lexical_similarity", "semantic_similarity"]
    ].mean().round(4)

    summary["score_difference"] = (
        summary["semantic_similarity"]
        - summary["lexical_similarity"]
    ).round(4)

    # Save experimental results.
    comparison.to_csv(
        "results/similarity_scores.csv",
        index=False
    )

    summary.to_csv(
        "results/category_summary.csv"
    )

    print("\n" + "=" * 60)
    print("WORDSCOPE - MODEL COMPARISON")
    print("=" * 60)

    print("\nTotal sentence pairs:", len(comparison))

    print("\nCategory-wise Comparison:")
    print(summary)

    print("\nDetailed Results:")
    print(comparison.head(10).to_string(index=False))

    print("\nResults saved successfully:")
    print("results/similarity_scores.csv")
    print("results/category_summary.csv")


if __name__ == "__main__":
    run_comparison()
