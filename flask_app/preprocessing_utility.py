import numpy as np
import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure the stop words and lemmatizer are downloaded
nltk.download('stopwords')
nltk.download('wordnet')

# Load the stop words once globally
STOP_WORDS = set(stopwords('english'))
LEMMATIZER = WordNetLemmatizer()

def preprocessing_text(text) :
    """
    Applies multiples text of preprocessing steps :
    - Lowercasing
    - Removing stop words
    - Removing numbers
    - Removing punctuations
    - Removing urls 
    - lemmatizer
    """
    if not isinstance(text, str) :
        return ""

    # Lowercase and tokenizer
    words = text.lower().split()

    # Removing stop words , numbers and lemmatize
    words = [
        LEMMATIZER.lemmatize(re.sub(r'\d+','',word)) # Removing numbers and lemmatize
        for word in words if word not in STOP_WORDS
    ]

    # Removing punctuation
    cleaned_text = ' '.join(words)
    cleaned_text = re.sub(f"[{re.escape(string.punctuation)}]"," ",cleaned_text)
    cleaned_text = re.sub(r"https?://\S+|www\.\S+", "", cleaned_text) # Removing URLs
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()  # Remove extra spaces

    return cleaned_text

def remove_small_sentences(df, column='text', min_words = 1) :
    """
    Removes rows where the specified column contains sentences with fewer then 'min_words' words.
    """
    return df[df[column].apply(lambda x: len(str(x).split()) >= min_words)].reset_index(drop=True)