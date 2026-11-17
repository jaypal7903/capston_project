# data preprocessing

import numpy as np
import pandas as pd
import os
import re
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from src.logger import logging
nltk.download("stopwords")
nltk.download("wordnet")

def preprocess_dataframe(df, col= 'text'):
    """
    Preprocess dataframe by applying text preprocessing to a specific column.

    Args :
        df (pd.DataFrame) : The preprocess dataFrame.
        col (str) : The name of column containing text.

    Returns :
        pd.DataFrame : The preprocessed dataframe.
    """
    # Intialize lemmatizer and stop words 
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    def preprocess_text(text):
        """Helper function to preprocess single text string."""
        # Remove Urls
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        # Remove numbers
        text = ''.join([char for char in text if not char.isdigit()])
        # Convert to lowercase
        text = text.lower()
        # Remove punctuations
        text = re.sub('[%s]' % re.escape(string.punctuation), ' ', text)
        text = text.replace('؛', "")
        text = re.sub('\s+', ' ', text).strip()
        # Remove stop words
        text = " ".join([word for word in text.split() if word not in stop_words])
        # Lemmatization
        text = " ".join([lemmatizer.lemmatize(word) for word in text.split()])
        return text

    # Apply preprocessing to the specific column
    df[col] = df[col].apply(preprocess_text)

    # Drop rows with NaN values
    df = df.dropna(subset=[col])
    logging.info("data preprocessing completed")
    return df

def main():
    try:
        # featch the data from data/row
        train_df = pd.read_csv('./data/raw/train.csv')
        test_df = pd.read_csv('./data/raw/test.csv')
        logging.info('data loaded properly')

        # Transform the data
        train_processed_data = preprocess_dataframe(train_df,'review')
        test_processed_data = preprocess_dataframe(test_df, 'review')

        # stored data inside data/processed
        data_path = os.path.join("./data","interim")
        os.makedirs(data_path,exist_ok=True)

        train_processed_data.to_csv(os.path.join(data_path, "train_processed.csv"), index=False)
        test_processed_data.to_csv(os.path.join(data_path, "test_processed.csv"), index=False)

        logging.info('Preprocessed data save to : %s', data_path)

    except Exception as e:
        logging.error('Failed to complete the data transformation process: %s', e)
        print(f"Error: {e}")

if __name__ == "__main__" :
    main()