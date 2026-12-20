import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def create_comparison_chart():

    # Load category-wise results.
    data = pd.read_csv("results/category_summary.csv")

    # Prepare chart data.
    categories = data["category"].tolist()
    lexical_scores = data["lexical_similarity"].tolist()
    semantic_scores = data["semantic_similarity"].tolist()

    # Define bar positions.
    x = range(len(categories))
    width = 0.35

    # Create figure.
    plt.figure(figsize=(12, 7))

    plt.bar(
        [position - width / 2 for position in x],
        lexical_scores,
        width,
        label="TF-IDF (Lexical Similarity)",
        color="#2563EB"
    )

    plt.bar(
        [position + width / 2 for position in x],
        semantic_scores,
        width,
        label="Sentence Transformer (Semantic Similarity)",
        color="#F59E0B"
    )

    # Add labels and title.
    plt.title(
        "WordScope: Lexical vs Semantic Similarity",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Sentence Pair Categories", fontsize=12)
    plt.ylabel("Average Cosine Similarity", fontsize=12)

    plt.xticks(
        list(x),
        categories,
        rotation=15,
        ha="right"
    )

    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()

    # Save chart.
    output_path = Path("results/comparison_chart.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print("Comparison chart created successfully!")
    print("Saved at:", output_path)

    plt.show()


def create_score_distribution_chart():

    # Load individual sentence-pair results.
    data = pd.read_csv("results/similarity_scores.csv")

    # Create sentence pair numbers.
    pair_numbers = range(1, len(data) + 1)

    # Create chart.
    plt.figure(figsize=(13, 7))

    plt.plot(
        pair_numbers,
        data["lexical_similarity"],
        marker="o",
        label="TF-IDF",
        linewidth=2
    )

    plt.plot(
        pair_numbers,
        data["semantic_similarity"],
        marker="s",
        label="Semantic Similarity",
        linewidth=2
    )

    plt.title(
        "WordScope: Individual Sentence Pair Similarity Scores",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Sentence Pair Number")
    plt.ylabel("Cosine Similarity Score")

    plt.ylim(0, 1.05)
    plt.xticks(range(1, len(data) + 1, 2))

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    output_path = Path("results/score_distribution.png")

    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print("Score distribution chart created successfully!")
    print("Saved at:", output_path)

    plt.show()




if __name__ == "__main__":
    create_comparison_chart()
    create_score_distribution_chart()

