# Optimus Automate ML Track - Task 4: Retail Reviews Sentiment NLP Engine

This repository contains an end-to-end Natural Language Processing (NLP) framework engineered to classify unstructured raw text reviews into distinct discrete sentiment spaces: **Positive**, **Neutral**, or **Negative**.

## 🛠️ Implementation Highlights
* **Text Normalization Pipe:** Built a custom regex compilation string pipeline to force text lowercasing, strip special character signatures, dissolve alpha-numeric disruptions, and remove excessive whitespaces.
* **Lexicon Transformation:** Tokenized processed review strings and extracted sparse statistical arrays utilizing a **TF-IDF Vectorizer** operating with custom English stop-word filtration bounds.
* **Classifier Contrast:** Constructed and trained a statistical **Multinomial Naive Bayes** classifier, benchmarking its generalization capabilities directly against a maximum-margin **Linear Support Vector Machine (SVM)** architecture.

## 📊 Evaluation Parameters
* Multi-class Classification Reports (F1-Score, Precision, and Recall metrics per sentiment class).
* Heatmap-annotated Confusion Matrices tracking prediction distribution.

## 📂 Source Code Environment
* Run File: `sentiment_analysis.ipynb`
* Core Ecosystem: Python 3.14, Scikit-Learn, Regex, Pandas, NumPy, Seaborn
