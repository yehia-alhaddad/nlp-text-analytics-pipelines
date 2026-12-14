# Sentiment Analysis & NLP Pipeline

An end-to-end Natural Language Processing (NLP) and sentiment classification system built on the IMDB Movie Reviews dataset, progressing from raw text cleaning and exploratory analysis to classical machine learning, deep learning (Bidirectional LSTM), and stratified hyperparameter tuning.

## Pipeline Stages

### 1. Data Cleaning & Standardization (`src/data_cleaning.py`)
- Ingests raw `IMDB Dataset.csv` with `ISO-8859-1` encoding and standardizes columns to `message` and `label`.
- Audits dataset shape, missing values, duplicate rows, and class balance, then exports a deduplicated UTF-8 dataset (`imdb_clean.csv`).

### 2. Exploratory Data Analysis & Text Preprocessing (`notebooks/01_eda_and_preprocessing.ipynb`)
- Visualizes sentiment class distributions, review length distributions, and `WordCloud` representations.
- Implements regex-based noise removal, contraction expansion (`contractions`), NLTK stopword filtering, and `WordNetLemmatizer` normalization.
- Extracts top N-gram frequencies using `CountVectorizer`.

### 3. Classical ML & Deep Learning Models (`notebooks/02_sentiment_classification_models.ipynb`)
- **Feature Engineering:** `TfidfVectorizer` for sparse linear/tree baselines and Keras `Tokenizer` + `pad_sequences` for sequence modeling.
- **Models Benchmarked:**
  - Logistic Regression
  - Linear Support Vector Machine (`LinearSVC`)
  - Random Forest Classifier
  - **Bidirectional LSTM (TensorFlow/Keras):** `Embedding` → `Bidirectional(LSTM)` → `Dropout` → `Dense` classification head.
- Evaluates models using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix heatmaps.

### 4. Hyperparameter Tuning & Cross-Validation (`notebooks/03_hyperparameter_tuning.ipynb`)
- Uses `StratifiedKFold` cross-validation with `RandomizedSearchCV` over `loguniform` and `randint` parameter distributions inside Scikit-learn `Pipeline` objects for Logistic Regression, `LinearSVC`, and Random Forest.

## Repository Structure
``text
├── src/
│   └── data_cleaning.py
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb
│   ├── 02_sentiment_classification_models.ipynb
│   └── 03_hyperparameter_tuning.ipynb
├── docs/
│   └── technical_report.pdf
└── README.md
``

## Tech Stack
- **Languages & Frameworks:** Python 3, TensorFlow / Keras, Scikit-learn
- **NLP & Data:** NLTK, `contractions`, `wordcloud`, Pandas, NumPy, SciPy
- **Visualization:** Matplotlib, Seaborn