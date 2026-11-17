
# register_model.py

import json
import mlflow
import dagshub
import warnings
from pathlib import Path
from src.logger import logging

warnings.filterwarnings("ignore")

# Below code block is for production use
# -------------------------------------------------------------------------------------
# Set up DagsHub credentials for MLflow tracking
# dagshub_token = os.getenv("CAPSTONE_TEST")
# if not dagshub_token :
#     raise EnvironmentError("CAPSTONE_TEST environment variable is not set")

# os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_token
# os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token

# dagshub_uri = "https://dagshub.com"
# repo_owner='techjaypal007'
# repo_name='capston_project'

# # Set up mlflow URI
# mlflow.set_tracking_uri(f'{dagshub_uri}/{repo_owner}/{repo_name}.mlflow')


# Below code block is for local use
# -------------------------------------------------------------------------------------
mlflow.set_tracking_uri('https://dagshub.com/techjaypal007/capston_project.mlflow')
dagshub.init(repo_owner='techjaypal007', repo_name='capston_project', mlflow=True)
# -------------------------------------------------------------------------------------

def load_model_info(file_path: str) -> dict:
    """Load model information from JSON file."""

    try:
        with open(file_path, "r") as file:
            model_info = json.load(file)

        required_keys = ["run_id", "model_path"]

        for key in required_keys:
            if key not in model_info:
                raise KeyError(f"Missing '{key}' in model information JSON.")

        logging.info("Model information loaded from: %s", file_path)
        return model_info

    except FileNotFoundError:
        logging.error("Model information file not found: %s", file_path)
        raise

    except Exception as e:
        logging.error("Error loading model information: %s", e)
        raise

def get_logged_model(client, run_id: str, model_path: str):
    """Find the logged model associated with the given MLflow run."""

    try:
        # Get run information
        run = client.get_run(run_id)

        experiment_id = run.info.experiment_id

        logging.info("Run ID: %s", run_id)
        logging.info("Experiment ID: %s", experiment_id)

        # Search models belonging to this run
        logged_models = client.search_logged_models(
            experiment_ids=[experiment_id],
            filter_string=f"source_run_id = '{run_id}'"
        )

        if not logged_models:
            raise ValueError(
                f"No logged models found for run ID: {run_id}. "
                "Please ensure Model Builder successfully logged the model."
            )

        # Match the model name with model_path
        matching_models = [
            model for model in logged_models
            if model.name == model_path
        ]

        if not matching_models:
            available_models = [
                model.name for model in logged_models
            ]

            raise ValueError(
                f"Model '{model_path}' not found in run '{run_id}'. "
                f"Available logged models: {available_models}"
            )

        # Select the latest matching model automatically
        selected_model = max(
            matching_models,
            key=lambda model: model.creation_timestamp or 0
        )

        logging.info("Logged model found successfully.")
        logging.info("Model ID: %s", selected_model.model_id)
        logging.info("Model name: %s", selected_model.name)

        return selected_model

    except Exception as e:
        logging.error("Error finding logged model: %s", e)
        raise

def register_model(model_name: str, model_info: dict):
    """Register the logged model to the MLflow Model Registry."""

    try:
        client = mlflow.tracking.MlflowClient()

        run_id = model_info["run_id"]
        model_path = model_info["model_path"]

        # Automatically retrieve logged model
        logged_model = get_logged_model(
            client=client,
            run_id=run_id,
            model_path=model_path
        )

        # MLflow 3.x model URI
        model_uri = f"models:/{logged_model.model_id}"

        logging.info("Model URI: %s", model_uri)

        # Register model
        model_version = mlflow.register_model(
            model_uri=model_uri,
            name=model_name
        )

        logging.info("Model registered successfully. Version: %s", model_version.version)

        # Transition model to Staging
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Staging"
        )

        logging.info("Model '%s' version '%s' transitioned to Staging.", model_name, model_version.version)
        return model_version

    except Exception as e:
        logging.error("Error during model registration: %s", e)
        raise

def main():

    try:
        # Automatically locate JSON file from project root
        project_root = Path.cwd()
        model_info_path = (project_root / "reports" / "experiment_info.json")

        # Load model information
        model_info = load_model_info(str(model_info_path))

        # Model registry name
        model_name = "my_model"

        # Register model
        registered_model = register_model(
            model_name=model_name,
            model_info=model_info
        )

        logging.info("Model registration process completed successfully.")
        print(f"Model registered successfully! Version: {registered_model.version}")

    except Exception as e:
        logging.error(
            "Failed to complete model registration process: %s", e)
        print(f"Error: {e}")

if __name__ == "__main__":
    main()