'''
AI Text Detector

Using data analysis from CPSC473_FinalProject.py, we have found that using SVC with TweetTokenizer and TF-IDF Vectorizer produces the best results.

Before running the program, make sure all required packages are installed:
`pip install nltk joblib`
'''
import warnings

import sys
import re
import nltk
import joblib
from nltk.tokenize import word_tokenize, TweetTokenizer
from nltk.corpus import stopwords


def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'\n', ' ', text)  # remove newlines
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()  # remove extra whitespace
    return text

def rem_stopwords(text):
    text = word_tokenize(text)
    text = [w for w in text if w not in stopWords]
    text = ' '.join(text)
    return text

def tweetTokenizer(text):
    tok = TweetTokenizer()
    return tok.tokenize(text)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Invalid number of arguments. Correct way to run is `python AITextDetector.py [filename].txt`")
    else:
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab')
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        stopWords = set(stopwords.words('english'))

        filename = sys.argv[1]
        file = open(filename, errors="ignore")
        USER_TEXT = file.read()
        print(USER_TEXT)

        USER_TEXT = clean_text(USER_TEXT)
        USER_TEXT = rem_stopwords(USER_TEXT)
        vectorizer = joblib.load("models/vectorizer.pkl")
        X_test_tokenized = [USER_TEXT]
        test_tokenized_text = vectorizer.transform(X_test_tokenized)

        clf = joblib.load("models/model.pkl")
        predictions = clf.predict(test_tokenized_text)
        predict_proba = clf.predict_proba(test_tokenized_text)
        
        classes = ['\033[32mHuman\033[0m', '\033[31mAI-Generated\033[0m']
        prediction = predictions[0]
        prediction_conf = predict_proba[0]

        print(f"\nThe text in {filename} is {classes[prediction]} with a \033[32m{(prediction_conf[prediction]*100).round(2)}%\033[0m confidence")

