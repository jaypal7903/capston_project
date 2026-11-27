
import numpy as np
import pandas as pd
import json
import pickle
from sklearn.metrics import accuracy_score, recall_score, precision_score, roc_auc_score
import logging
import mlflow
import mlflow.sklearn
import dagshub
import os
from src.logger import logging

# Below code block is for production use
# -------------------------------------------------------------------------------------
# Set up DagsHub credentials for MLflow tracking
dagshub_token = os.getenv("CAPSTONE_TEST")
if not dagshub_token:
    raise EnvironmentError("CAPSTONE_TEST environment variable is not set")

os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_token
os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token

dagshub_uri = "https://dagshub.com"
repo_owner = 'techjaypal007'
repo_name = 'capston_project'

# Set up mlflow URI
mlflow.set_tracking_uri(f'{dagshub_uri}/{repo_owner}/{repo_name}.mlflow')


# Below code block is for local use
# -------------------------------------------------------------------------------------
# mlflow.set_tracking_uri('https://dagshub.com/techjaypal007/capston_project.mlflow')
# dagshub.init(repo_owner='techjaypal007', repo_name='capston_project', mlflow=True)
# -------------------------------------------------------------------------------------


def load_model(file_path: str):
    """Load the trained model from a file."""
    try:
        with open(file_path, 'rb') as file:
            model = pickle.load(file)
        logging.info('Model loaded from: %s', file_path)
        return model
    except FileNotFoundError as e:
        logging.error('File Not Found: %s', file_path)
        raise
    except Exception as e:
        logging.error('Unexpected error occured while loading the model: %s', e)
        raise


def load_data(file_path: str) -> pd.DataFrame:
    """Load a data from a csv file."""
    try:
        df = pd.read_csv(file_path)
        logging.info('Data Loaded from %s', file_path)
        return df
    except pd.errors.ParserError as e:
        logging.error('Failed to parse the csv file: %s', e)
        raise
    except Exception as e:
        logging.error('Unexpected error occured while loading the data: %s', e)
        raise


def evaluate_model(clf, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate the model and return the evaluation metrics."""
    try:
        y_pred = clf.predict(x_test)
        y_test_proba = clf.predict_proba(x_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_test_proba)

        metrics_dict = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'auc': auc
        }
        logging.info('Model evaluation metrics calculated.')
        return metrics_dict
    except Exception as e:
        logging.error('Error during model evaluation: %s', e)
        raise


def save_metrics(metrics: dict, file_path: str) -> None:
    """Save the evaluation metrics to a json file."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, 'w') as file:
            json.dump(metrics, file, indent=4)
        logging.info('Metrics save to %s', file_path)
    except Exception as e:
        logging.error('Error occurs while saving the metrics: %s', e)
        raise


def save_model_info(run_id: str, model_uri: str, model_path: str, file_path: str) -> None:
    """Save the model run ID and path to a JSON file."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        model_info = {
            'run_id': run_id,
            'model_uri': model_uri,
            'model_path': model_path
        }

        with open(file_path, 'w') as file:
            json.dump(model_info, file, indent=4)
        logging.debug('Model info saved to %s', file_path)
    except Exception as e:
        logging.error('Error occurs while saving the model info: %s', e)
        raise


def main():
    mlflow.set_experiment("my-dvc-pipeline")
    with mlflow.start_run() as run:  # Start an mlflow run
        try:
            clf = load_model('./models/model.pkl')
            test_data = load_data('./data/processed/test_bow.csv')

            x_test = test_data.iloc[:, :-1].values
            y_test = test_data.iloc[:, -1].values

            metrics = evaluate_model(clf, x_test, y_test)

            save_metrics(metrics, './reports/metrics.json')

            # Log metrics to mlflow
            for metrics_name, metrics_value in metrics.items():
                mlflow.log_metric(metrics_name, metrics_value)

            # Log Model parameters to Mlflow
            if hasattr(clf, 'get_params'):
                params = clf.get_params()
                for param_name, param_value in params.items():
                    mlflow.log_param(param_name, param_value)

            # Log model to mlflow
            logged_model = mlflow.sklearn.log_model(
                sk_model=clf,
                artifact_path="model",
                input_example=x_test[:5]
            )

            # Get model URI
            model_uri = logged_model.model_uri

            # Save model info
            save_model_info(
                run.info.run_id,
                model_uri,
                "model",
                './reports/experiment_info.json'
            )

            # Log the metrics file to Mlflow
            mlflow.log_artifact('./reports/metrics.json')

        except Exception as e:
            logging.error('Failed to completed model evaluation process: %s', e)
            raise


if __name__ == "__main__":
    main()
