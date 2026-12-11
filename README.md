# Sentiment Dataset Preprocessing Pipeline (NLP)

Python data preparation and quality-assurance pipeline for sentiment analysis on the IMDB movie reviews dataset.

## Technical Implementation (`stemming.py`)
- Loads `IMDB Dataset.csv` with `ISO-8859-1` encoding and standardizes schema (`message`, `label`).
- Performs automated data profiling: shape inspection, missing-value checks, duplicate detection, and class balance verification.
- Deduplicates records and exports a clean UTF-8 dataset (`imdb_clean.csv`) ready for downstream tokenization, stemming, and sentiment classification.

## Tech Stack
- Python 3, Pandas

## Team
Developed collaboratively by Group 36.