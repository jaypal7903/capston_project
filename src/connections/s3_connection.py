import boto3
import pandas as pd
import logging
from src.logger import logging
from io import StringIO

class s3_operations :
    def __init__(self, bucket_name, aws_access_key, aws_secret_key,region_name = "us-east-1") :
        """
        Intialize the s3_operations class with AWS credentials and s3 bucket details.
        """
        self.bucket_name = bucket_name
        self.s3_client = boto3.client(
            's3',
            aws_access_key_id = aws_access_key,
            aws_secret_access_key = aws_secret_key,
            region_name = region_name
        )
        logging.info("Data Ingestion from s3 bucket intialized")

    def featch_file_from_s3(self, file_key):
        """
        Featches a CSV file from s3 bucket and returns it as a pandas DataFrame.
        : param file_key : s3 file path (e.g., 'data/data.csv')
        : returns: pandas DataFrame
        """
        try :
            logging.info(f"Featching file from: '{file_key}' from s3 bucket '{self.bucket_name}'...")
            obj = self.s3_client.get_object(Bucket=self.bucket_name, Key= self.file_key)
            df = pd.read_csv(StringIO(obj['Body'].read().decode('utf-8')))
            logging.info(f"Successfully featched and loaded '{file_key}' from s3 that has {len(df)} records.")
            return df
        except Exception as e :
            logging.exception(f"Failed to featch '{file_key}' from s3: {e}")
            raise None