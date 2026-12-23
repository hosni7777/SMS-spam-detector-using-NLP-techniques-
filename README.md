# SMS Spam Detector using NLP techniques

This project classifies SMS messages as spam or ham (normal messages). I tried several ways of turning text into numbers and several classifiers, compared them, and then built a small Streamlit web app around the model that worked best.

## Dataset

I used the SMS Spam Collection from the UCI Machine Learning Repository (Tiago A. Almeida and José María Gómez Hidalgo, CC BY 4.0). It has 5,572 messages. After removing duplicates, 5,157 remain, and about 12.4% of them are spam. I split the data 80/20 with stratification, giving 4,125 messages for training and 1,032 for testing.

## How it works

Each message is cleaned first. The text is lowercased, links are replaced with the word "url" and numbers with "num", and punctuation is removed. Then the text is tokenized, stopwords are removed, and the remaining words are lemmatized. I kept the words "won", "not" and "no" because they matter for spam detection. This preprocessing code is in spam_utils.py, so the notebook and the app clean text exactly the same way.

I compared four text representations: Bag-of-Words, TF-IDF, TF-IDF with bigrams, and Word2Vec, where each message is the average of its word vectors. The models were Naive Bayes, Logistic Regression, Linear SVM and a small neural network (MLP).

## Results

These scores are on the 1,032 test messages, sorted by F1 score:

```
Features          Model                 Accuracy  Precision  Recall  F1
BoW               Linear SVM            0.986     0.975      0.914   0.944
TF-IDF            Linear SVM            0.985     0.983      0.898   0.939
TF-IDF (1-2)      Linear SVM            0.985     0.983      0.898   0.939
BoW               Naive Bayes           0.984     0.944      0.930   0.937
Word2Vec          Neural Net (MLP)      0.981     0.935      0.906   0.921
BoW               Logistic Regression   0.980     0.973      0.859   0.913
Word2Vec          Linear SVM            0.977     0.926      0.883   0.904
Word2Vec          Logistic Regression   0.976     0.919      0.883   0.900
TF-IDF (1-2)      Naive Bayes           0.977     1.000      0.812   0.897
TF-IDF (1-2)      Logistic Regression   0.976     0.964      0.836   0.895
TF-IDF            Logistic Regression   0.973     0.946      0.828   0.883
TF-IDF            Naive Bayes           0.965     1.000      0.719   0.836
```

Bag-of-Words with a Linear SVM came out on top, so that is the model the app uses. To make sure the result wasn't just a lucky split, I also ran 5-fold cross-validation. The mean scores were 0.983 accuracy, 0.958 precision, 0.902 recall and 0.929 F1.

I also made a few decision boundary plots by reducing the features to two dimensions with Truncated SVD. They are in logreg_boundary.png, svm_boundary.png and bow_vs_tfidf_boundaries.png.

## Files

```
spam_classifier.ipynb  the full analysis: data, preprocessing, models, comparison and plots
app.py                 the Streamlit web app
spam_utils.py          text preprocessing shared by the notebook and the app
spam_model.joblib      the trained vectorizer and Linear SVM
spam.csv               the dataset
requirements.txt       Python packages
setup_venv.bat         one-step setup on Windows
```

## Running it

On Windows, run setup_venv.bat. It creates a virtual environment, installs everything and downloads the NLTK data.

On other systems:

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ['stopwords','punkt','punkt_tab','wordnet']]"
```

Then start the app:

```
streamlit run app.py
```

In the app you can type a message to see whether the model thinks it is spam, along with the cleaned text and which words pushed the decision one way or the other. There are also some example messages and a box for checking many messages at once.

To retrain the model, run all the cells in the notebook. The last cell saves a new spam_model.joblib. The saved model was made with scikit-learn 1.9.1, so if you use a different version, retrain it first.
