# 📩 SMS Spam Detector

This project classifies SMS messages as **spam** or **ham** (not spam). It compares several text representations and machine-learning models, then serves the best one through a small **Streamlit** web app.

## Results

The models are evaluated on a stratified 20% held-out test set: 1,032 messages, after removing duplicates.

| Features | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **BoW** | **Linear SVM** | **0.986** | **0.975** | **0.914** | **0.944** |
| TF-IDF | Linear SVM | 0.985 | 0.983 | 0.898 | 0.939 |
| TF-IDF (1–2 grams) | Linear SVM | 0.985 | 0.983 | 0.898 | 0.939 |
| BoW | Naive Bayes | 0.984 | 0.944 | 0.930 | 0.937 |
| Word2Vec | Neural Net (MLP) | 0.981 | 0.935 | 0.906 | 0.921 |
| BoW | Logistic Regression | 0.980 | 0.973 | 0.859 | 0.913 |
| Word2Vec | Linear SVM | 0.977 | 0.926 | 0.883 | 0.904 |
| Word2Vec | Logistic Regression | 0.976 | 0.919 | 0.883 | 0.900 |
| TF-IDF (1–2 grams) | Naive Bayes | 0.977 | 1.000 | 0.812 | 0.897 |
| TF-IDF (1–2 grams) | Logistic Regression | 0.976 | 0.964 | 0.836 | 0.895 |
| TF-IDF | Logistic Regression | 0.973 | 0.946 | 0.828 | 0.883 |
| TF-IDF | Naive Bayes | 0.965 | 1.000 | 0.719 | 0.836 |

The chosen model is **Bag-of-Words + Linear SVM**. Under 5-fold stratified cross-validation it scores:
accuracy **0.983 ± 0.006**, precision **0.958 ± 0.034**, recall **0.902 ± 0.025**, F1 **0.929 ± 0.024**.

### Decision boundaries (features reduced to 2D with Truncated SVD)

| Logistic Regression | Linear SVM |
|---|---|
| ![Logistic Regression boundary](logreg_boundary.png) | ![SVM boundary](svm_boundary.png) |

![BoW vs TF-IDF decision boundaries](bow_vs_tfidf_boundaries.png)

## Pipeline

1. **Preprocessing** ([spam_utils.py](spam_utils.py)): text is lowercased, links become `url` and numbers become `num`. Punctuation is removed, the text is tokenized, stopwords are dropped (except *won* / *not* / *no*), and words are lemmatized.
2. **Representation:** Bag-of-Words, TF-IDF, TF-IDF with bigrams, or averaged Word2Vec embeddings.
3. **Models:** Multinomial Naive Bayes, Logistic Regression, Linear SVM and an MLP.
4. **Evaluation:** accuracy, precision, recall and F1, plus a confusion matrix and cross-validation.

## Project structure

```
├── Untitled.ipynb          # Full analysis: EDA, preprocessing, models, comparison, plots
├── app.py                  # Streamlit web app
├── spam_utils.py           # Preprocessing shared by notebook and app
├── spam_model.joblib       # Trained BoW vectorizer + Linear SVM
├── spam.csv                # Dataset
├── requirements.txt
├── setup_venv.bat          # One-click Windows setup
└── *.png                   # Decision-boundary plots
```

## Getting started

**Windows (one click):**

```bat
setup_venv.bat
```

**Any OS:**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ['stopwords','punkt','punkt_tab','wordnet']]"
```

### Run the web app

```bash
streamlit run app.py
```

In the app you can type a message and see its prediction and decision score. It also shows the cleaned text and how much each word pushed the decision toward spam or ham. Built-in test messages and a batch mode are included.

### Re-train the model

Open the notebook and run all cells. The `joblib.dump` cell writes a new `spam_model.joblib`.

> **Note:** `spam_model.joblib` was saved with scikit-learn 1.9.1. If you use a different scikit-learn version, re-run the notebook to regenerate the model.

## Dataset

This project uses the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago A. Almeida and José María Gómez Hidalgo (UCI Machine Learning Repository, CC BY 4.0). It has 5,572 messages, which drop to 5,157 after removing duplicates. About 12.4% of them are spam.
