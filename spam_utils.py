"""Shared text preprocessing — identical to the notebook's preprocess()."""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for pkg, path in [("stopwords", "corpora/stopwords"), ("punkt", "tokenizers/punkt"),
                  ("punkt_tab", "tokenizers/punkt_tab"), ("wordnet", "corpora/wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english")) - {"won", "not", "no"}  # keep important words
LEMMATIZER = WordNetLemmatizer()


def preprocess(text: str) -> str:
    text = text.lower()                                    # 1. lowercase
    text = re.sub(r"http\S+|www\.\S+", " url ", text)      # 2. links -> 'url'
    text = re.sub(r"\d+", " num ", text)                   # 3. numbers -> 'num'
    text = re.sub(r"[^a-z\s]", " ", text)                  # 4. remove punctuation/symbols
    tokens = word_tokenize(text)                           # 5. tokenize
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]  # 6. stopwords
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]     # 7. lemmatize
    return " ".join(tokens)
