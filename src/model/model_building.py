import numpy as np
import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression
import yaml
from src.logger import logging

def load_data(file_path: str) -> pd.DataFrame :
    """Load the data from the csv file."""
    try:
        df = pd.read_csv(file_path)
        logging.info('Load the data from csv file: %s', file_path)
        return df
    except pd.errors.ParserError as e:
        logging.error('Failed to parse csv the csv file: %s',e)
        raise
    except Exception as e:
        logging.error('Unexpeted errror while loading the data: %s',e)
        raise

def train_model(x_train : pd.DataFrame, y_train: pd.DataFrame) -> LogisticRegression :
    """Train the logisticregression model."""
    try:
        clf = LogisticRegression(C=1, solver='liblinear',penalty='l1')
        clf.fit(x_train,y_train)
        logging.info("Model training completed.")
        return clf
    except Exception as e:
        logging.error('Error during model training: %s',e)
        raise

def save_model(model, file_path : str) -> None :
    """Save the trained model to file."""
    try: 
        with open(file_path,'wb') as file :
            pickle.dump(model,file)
        logging.info("Model dump to: %s",file_path)
    except Exception as e:
        logging.error('Error occurs while saving the model: %s',e)
        raise

def main():
    try:
        train_data = load_data('./data/processed/train_bow.csv')
        x_train = train_data.iloc[:,:-1].values
        y_train = train_data.iloc[:,-1].values

        clf = train_model(x_train, y_train)
        save_model(clf,'models/model.pkl')
    except Exception as e:
        logging.error('Faild to completed model building process: %s',e)
        print(f"Error: {e}")

if __name__ == "__main__":
    main()