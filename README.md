# WordScope

### Beyond Words. Discovering Meaning.

**WordScope** is an NLP-based sentence similarity analysis project that explores how machines identify relationships between sentences that use different words but communicate similar meanings.

The project compares traditional lexical similarity with transformer-based semantic similarity to understand how different NLP approaches interpret sentence relationships.

---

## Research Question

**Can machines recognize similar meanings when sentences use different words?**

## Project Objectives

- Implement a lexical similarity engine using TF-IDF.
- Implement a semantic similarity engine using Sentence Transformers.
- Compare both approaches using cosine similarity.
- Analyze sentence pairs across different similarity categories.
- Generate visualizations to interpret experimental results.

## Key Features

- TF-IDF-based lexical similarity.
- Transformer-based semantic similarity.
- Sentence pair comparison.
- Automated experimental analysis.
- Category-wise similarity scores.
- CSV result generation.
- Data visualization using Matplotlib.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13 | Core programming language |
| Pandas | Dataset handling and analysis |
| Scikit-learn | TF-IDF and cosine similarity |
| Sentence Transformers | Semantic embeddings |
| PyTorch | Deep learning model execution |
| Matplotlib | Data visualization |
| Hugging Face | Pretrained model access |

## Project Architecture

WordScope consists of four main processing modules:

1. **Lexical Similarity Engine:** Converts sentences into TF-IDF vectors and calculates lexical similarity.
2. **Semantic Similarity Engine:** Generates sentence embeddings using a pretrained transformer model.
3. **Comparison Engine:** Combines the outputs and calculates category-wise average scores.
4. **Visualization Engine:** Generates charts to compare the experimental results.

---

## Dataset

The initial experiment uses a manually created dataset containing **30 sentence pairs**.

| Category | Sentence Pairs |
|---|---:|
| Similar Wording | 10 |
| Similar Meaning, Different Wording | 10 |
| Different Meaning | 10 |
| **Total** | **30** |

The category labels are used for grouping and analyzing results. They are not used to train either similarity model.

## Methodology

### 1. Lexical Similarity — TF-IDF

TF-IDF (Term Frequency–Inverse Document Frequency) converts sentences into numerical representations based on word importance.

The engine:

- Processes both sentence columns using a common vocabulary.
- Generates TF-IDF vectors.
- Calculates cosine similarity between corresponding sentence vectors.
- Measures lexical overlap between sentences.

### 2. Semantic Similarity — Sentence Transformers

The semantic engine uses the pretrained model:

`sentence-transformers/all-MiniLM-L6-v2`

The engine:

- Converts sentences into 384-dimensional embeddings.
- Represents contextual and semantic information.
- Calculates cosine similarity between sentence embeddings.
- Identifies semantic relationships even when sentences use different vocabulary.

### 3. Comparison

Both engines process the same dataset. Their similarity scores are merged and analyzed using category-wise averages.

**Important:** Similarity scores represent cosine similarity, not probabilities or classification accuracy percentages.

---

## Experimental Results

The initial experiment produced the following results:

| Category | TF-IDF | Semantic |
|---|---:|---:|
| Similar Wording | 0.5808 | 0.8807 |
| Similar Meaning, Different Wording | 0.0940 | 0.6436 |
| Different Meaning | 0.0250 | 0.0380 |

### Key Findings

**1. Similar wording**

Both approaches identified lexical and semantic relationships, with average scores of 0.5808 and 0.8807 respectively.

**2. Similar meaning with different wording**

The semantic model achieved an average score of 0.6436, compared with 0.0940 for TF-IDF.

This illustrates how transformer-based embeddings can capture relationships that traditional word-overlap methods may miss.

**3. Different meaning**

Both models produced low average scores in this category.

### Initial Observation

The experiment suggests that semantic embeddings can be particularly useful when sentences express similar meanings through different vocabulary.

These findings are exploratory and limited to the current manually created dataset. They should not be interpreted as proof of universal model superiority.

---

## Visualizations

WordScope generates two charts:

### 1. Model Comparison Chart

Compares category-wise average similarity scores for TF-IDF and Sentence Transformers.

File: `results/comparison_chart.png`

### 2. Individual Score Distribution

Displays individual sentence-pair similarity scores for both approaches.

File: `results/score_distribution.png`

---

## Project Structure

```text
WordScope/
│
├── data/
│   └── sentence_pairs.csv
│
├── notebooks/
│
├── results/
│   ├── category_summary.csv
│   ├── similarity_scores.csv
│   ├── comparison_chart.png
│   └── score_distribution.png
│
├── src/
│   ├── lexical_similarity.py
│   ├── semantic_similarity.py
│   ├── comparison.py
│   └── visualization.py
│
├── README.md
└── requirements.txt
```

---

## Installation and Setup

### Prerequisites

- Python 3.13
- pip
- Internet connection for the initial pretrained model download

### 1. Clone the Repository

```bash
git clone https://github.com/AsfandAmjad1/WordScope.git
cd WordScope
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running WordScope

### Run the Lexical Similarity Engine

```bash
python .\src\lexical_similarity.py
```

### Run the Semantic Similarity Engine

```bash
python .\src\semantic_similarity.py
```

### Run the Complete Comparison Pipeline

```bash
python .\src\comparison.py
```

### Generate Visualizations

```bash
python .\src\visualization.py
```

Generated CSV files and charts are stored in the `results/` directory.

---

## Limitations

- The initial dataset contains only 30 manually created sentence pairs.
- Manually assigned categories may introduce subjective bias.
- The dataset does not represent the full diversity of natural language.
- Cosine similarity does not guarantee logical equivalence or entailment.
- Results depend on the selected pretrained model and dataset.

## Future Improvements

- Expand the dataset with diverse real-world sentence pairs.
- Evaluate additional sentence embedding models.
- Use a larger independently labelled evaluation dataset.
- Introduce additional evaluation metrics.
- Develop an interactive Streamlit interface.
- Explore practical applications in NLP-based systems.

---

## Author

**Asfand Amjad**

Computer Science | AI & Software Development

GitHub: [@AsfandAmjad1](https://github.com/AsfandAmjad1)

---

## Project Status

**Core Implementation Completed**

- [x] Dataset creation and validation
- [x] TF-IDF lexical similarity engine
- [x] Semantic similarity engine
- [x] Model comparison pipeline
- [x] Experimental CSV outputs
- [x] Data visualizations
- [x] Project documentation

*WordScope is an exploratory NLP project built to investigate the difference between lexical and semantic sentence similarity.*