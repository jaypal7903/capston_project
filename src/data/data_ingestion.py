# data ingestion
import numpy as np
import pandas as pd
pd.set_option('future.no_silent_downcasting', True)

import os
from sklearn.model_selection import train_test_split
import yaml
import logging
from src.logger import logging
from src.connections import s3_connection
from pathlib import Path

def load_params(params_path : str) -> dict :
    """Load parameters form yaml file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logging.debug("Parameter retrived form %s", params_path)
        return params
    except FileNotFoundError:
        logging.error("File not found: %s", params_path)
        raise
    except yaml.YAMLError as e:
        logging.error("yaml error %s", e)
        raise
    except Exception as e:
        logging.error("Unexpected eror: %s", e)
        raise

def load_data(data_url: str) -> pd.DataFrame:
    """Load data from csv file."""
    try:
        df = pd.read_csv(data_url)
        logging.info("Data loaded from %s", data_url)
        return df
    except pd.errors.ParserError as e:
        logging.error('Failed to parse the csv file')
        raise
    except Exception as e:
        logging.error('Unexpected error occurred while loading the data: %s', e)
        raise

def preprocess_data(df : pd.DataFrame) -> pd.DataFrame :
    """Preprocess the data."""
    try:
        logging.info("preprocessing...")
        final_df = df[df['sentiment'].isin(['positive','negative'])]
        final_df['sentiment'] = final_df['sentiment'].replace({'positive': 1, 'negative' : 0})
        logging.info('data preprocessing completed')
        return final_df
    except KeyError as e:
        logging.error('Missing column in the dataframe: %s',e)
        raise
    except Exception as e:
        logging.error('Unexpected error during preprocessing: %s',e)
        raise

def save_data(train_df: pd.DataFrame, test_df : pd.DataFrame, data_path: str) -> None :
    """save the train and test datasets."""
    try:
        raw_data_path = os.path.join(data_path, 'raw')
        os.makedirs(raw_data_path, exist_ok=True)
        train_df.to_csv(os.path.join(raw_data_path, 'train.csv'), index=False)
        test_df.to_csv(os.path.join(raw_data_path, 'test.csv'), index=False)
        logging.debug("Train and test data saved to %s", raw_data_path)
    except Exception as e :
        logging.error("Unexpected error occured while saving the data: %s",e)
        raise

def main():
    try:
        params = load_params(params_path="params.yaml")
        test_size = params['data_ingestion']['test_size']
        # test_size = 0.20

        # Get project root directory
        ROOT_DIR = Path(__file__).resolve().parents[2]

        # Dataset path
        DATA_PATH = ROOT_DIR / "notebooks" / "data.csv"
        df = load_data(DATA_PATH)
        # s3 = s3_connection.s3_operations("bucket-name", "accesskey", "secretaccesskey")
        # df = s3.featch_file_from_s3("data.csv")

        final_df = preprocess_data(df=df)
        train_data , test_data = train_test_split(final_df, test_size=test_size, random_state=42)
        save_data(train_data, test_data, data_path='./data')
    
    except Exception as e:
        logging.error('Failed to completed the data ingestion proccess: %s',e)
        print(f"Error: {e}")

if __name__ == "__main__" :
    main()