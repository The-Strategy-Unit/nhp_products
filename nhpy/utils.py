"""
Configurable utilities for Python applications.

This module provides utilities for:
- Logging configuration with appropriate formatters
- Environment variable loading and validation with error handling
- Module name detection that works in scripts, notebooks, and interactive shells
- Scenario path construction and parameter management
- Type definitions for environment configuration and scenario results
"""

# %%
# Imports
import logging
import os
import re
import sys
from os import getenv
from pathlib import Path
from typing import cast

from dotenv import load_dotenv

from nhpy.az import (
    connect_to_container,
    find_latest_version,
    load_agg_params,
    load_agg_results,
)
from nhpy.config import EnvironmentVariableError
from nhpy.process_results import convert_results_format
from nhpy.types import EnvironmentConfig, ProcessContext, ScenarioParams, ScenarioPaths

# %% [markdown]
# Logging setup functions


# %%
def get_module_name():
    """Get current module name that works in both scripts and notebooks."""
    try:
        return __name__ if __name__ != "__main__" else Path(__file__).stem
    except (NameError, AttributeError):
        # We're in IPython/Jupyter
        try:
            from IPython import (  # noqa:  PLC0415
                get_ipython,  # pyright: ignore[reportPrivateImportUsage]
            )
            # noqa:  PLC0415

            ipython = get_ipython()
            if ipython is not None:
                return ipython.user_ns.get("__name__", "notebook")
            else:
                return "interactive"
        except (ImportError, AttributeError):
            return "interactive"


# %%
def get_logger(module=None):
    """Get logger with appropriate name."""
    logger_name = module or get_module_name()

    return logging.getLogger(logger_name)


# %%
def configure_logging(level: int = logging.INFO):
    """Configure logging with appropriate formatting."""
    # Import tqdm here to ensure it's available only when needed
    from tqdm.auto import tqdm  # noqa

    # Configure root logger - affects all loggers
    root_logger = logging.getLogger()

    # Suppress Azure SDK logs
    logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(
        logging.WARNING
    )
    logging.getLogger("azure.identity").setLevel(logging.WARNING)

    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Create a custom handler that works with tqdm
    class TqdmLoggingHandler(logging.Handler):
        def emit(self, record):
            try:
                msg = self.format(record)
                # Write to tqdm.write() which works with progress bars
                tqdm.write(msg)
                self.flush()
            except Exception:
                self.handleError(record)

    # Use the custom handler instead of StreamHandler
    handler = TqdmLoggingHandler()

    if level <= logging.DEBUG:
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s.%(funcName)s - %(levelname)s - %(message)s"
        )
    else:
        formatter = logging.Formatter("%(message)s")

    handler.setFormatter(formatter)
    root_logger.addHandler(handler)
    root_logger.setLevel(level)


# %% [markdown]
# Init logger

# %%
logger = get_logger()


# %% [markdown]
# Load env variables


# %%
def get_env_path(project_name: str) -> Path:
    # Write a docstring for this function
    """Get the path to the .env file based on OS conventions.
    Args:
        project_name: Name of the project to create the config directory for.
    Returns:
        Path: Path to the .env file.
    """
    if sys.platform == "win32":
        base = Path(os.getenv("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config"))

    return base / project_name / ".env"


# %%
def _load_dotenv_file(interpolate: bool = False) -> tuple[bool, Path]:
    """Load .env file with proper error handling.

    Args:
        interpolate: Whether to interpolate environment variables in the .env file.

    Returns:
        bool: True if .env file is loaded successfully.

    Raises:
        FileNotFoundError: If no .env file is found
        PermissionError: If permission is denied when accessing .env file
        IOError: If an I/O error occurs when reading .env file
    """
    repo_name = Path.cwd().name
    config_path = get_env_path(project_name=repo_name)
    local_path = Path(".env")

    # Try config path first
    if config_path.exists():
        try:
            load_dotenv(dotenv_path=config_path, interpolate=interpolate)
            return True, config_path / ".env"
        except (PermissionError, IOError) as e:
            logger.error(f"Error loading {config_path}: {e}")

    # Try local .env
    if local_path.exists():
        try:
            load_dotenv(dotenv_path=local_path, interpolate=interpolate)
            return True, local_path / ".env"
        except (PermissionError, IOError) as e:
            logger.error(f"Error loading {local_path}: {e}")
            raise

    error_msg = f"No .env file found in {config_path} or {local_path}"
    logger.error(error_msg)
    raise FileNotFoundError(error_msg)


# %%
def _validate_environment_variables(required_vars: list[str]) -> EnvironmentConfig:
    """Validate and return environment variables."""
    env_vars = {}
    missing_vars = []

    for var in required_vars:
        value = getenv(var)
        if not value:
            missing_vars.append(var)
        else:
            env_vars[var] = value

    if missing_vars:
        error_msg = f"Missing required environment variables: {', '.join(missing_vars)}"
        logger.error(error_msg)
        raise EnvironmentVariableError(message=error_msg, missing_vars=missing_vars)

    return cast(EnvironmentConfig, env_vars)


def _load_environment_variables() -> EnvironmentConfig:
    """
    Load required environment variables for Azure Storage and API access.

    Returns:
        EnvironmentConfig: Dictionary containing environment variables

    Raises:
        EnvironmentVariableError: If any required environment variable is missing
        FileNotFoundError: If .env file cannot be found
        PermissionError: If permission is denied when accessing .env file
        IOError: If an I/O error occurs when reading .env file
    """
    _load_dotenv_file()

    required_vars = ["AZ_STORAGE_EP", "AZ_STORAGE_RESULTS", "AZ_STORAGE_DATA"]

    return _validate_environment_variables(required_vars)


# %% [markdown]
# Scenario path and params


# %%
def _construct_results_path(params: ScenarioParams) -> ScenarioPaths:
    """
    Construct paths for the new scenario results.

    Args:
        params: Scenario parameters

    Returns:
        ScenarioPaths: Dictionary with result paths

    Raises:
        ValueError: If the run has no creation timestamp
    """
    created = params.get("create_datetime")
    if not isinstance(created, str) or not created.strip():
        raise ValueError("Expected a non-empty string for scenario field create_datetime")

    aggregated_results_path = (
        f"aggregated-model-results/{params['app_version']}/{params['dataset']}/"
        f"{params['scenario']}/{created}"
    )

    full_results_path = (
        f"full-model-results/{params['app_version']}/{params['dataset']}/"
        f"{params['scenario']}/{created}"
    )

    logger.info("📁 Result paths constructed:")
    logger.info(f"∑ Aggregated: {aggregated_results_path}")

    return ScenarioPaths(
        aggregated_results_path=aggregated_results_path,
        full_results_path=full_results_path,
        original_datetime=params["original_datetime"],
    )


# %%
def _load_scenario_params(
    results_path: str, account_url: str, container_name: str
) -> ScenarioParams:
    """
    Load parameters from an existing scenario using load_agg_params.

    Args:
        results_path: Path to the aggregated results
        account_url: Azure Storage account URL
        container_name: Azure Storage container name

    Returns:
        dict: Scenario parameters

    Raises:
        ValueError: If the saved scenario fields are missing or invalid
        Various Azure exceptions: For connection or file access issues
    """
    if not results_path:
        raise ValueError("Results path cannot be empty")

    if type(results_path) is not str:
        raise TypeError(f"{results_path} must be of type str")

    logger.info("Loading scenario parameters...")
    logger.debug(f"Loading parameters from: {results_path}")

    container_client = connect_to_container(account_url, container_name)

    params = load_agg_params(container_client, results_path)
    if not isinstance(params, dict):
        raise ValueError("Expected a JSON object in params.json")

    # Extract the datetime from the path
    original_datetime = Path(results_path.strip()).name

    # Check if the name matches the expected datetime format
    if re.match(r"^\d{8}_\d{6}$", original_datetime):
        params["original_datetime"] = original_datetime

    # nhp-aci supplies a new creation timestamp when submitting a rerun.
    fields = list(ScenarioParams.__required_keys__)
    if "create_datetime" in params:
        fields.append("create_datetime")
    for key in fields:
        value = params.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected a non-empty string for scenario field {key}")

    return cast(ScenarioParams, params)


def initialise_connections_and_params(
    results_path: str,
    account_url: str,
    results_container: str,
    data_container: str,
) -> ProcessContext:
    """
    Initialize connections and load parameters from the aggregated results.

    Args:
        results_path: Path to the aggregated model results
        account_url: Azure Storage account URL
        results_container: Azure Storage container for results
        data_container: Azure Storage container for data

    Returns:
        dict containing all necessary objects and parameters for processing

    Raises:
        FileNotFoundError: If results folder or data version not found
    """
    # Connections and params
    results_connection = connect_to_container(account_url, results_container)
    data_connection = connect_to_container(account_url, data_container)
    params = load_agg_params(results_connection, results_path)

    # Get info from the results file
    scenario_name = params["scenario"]
    trust = params["dataset"]
    model_version = params["app_version"]
    baseline_year = int(params["start_year"])
    run_id = params["create_datetime"]

    # Patch model version for loading the data. Results folder name truncated,
    # e.g. v3.0 does not show the patch version. But data stores in format v3.0.1
    model_version_data = find_latest_version(data_connection, params["app_version"])
    logger.info(f"Using data: {model_version_data}")
    if model_version_data == "N/A":
        raise FileNotFoundError("Results folder not found")

    # Add principal to the "vanilla" model results
    actual_results_df = load_agg_results(results_connection, results_path)
    actual_results_df = convert_results_format(actual_results_df)

    return {
        "results_connection": results_connection,
        "data_connection": data_connection,
        "params": params,
        "scenario_name": scenario_name,
        "trust": trust,
        "model_version": model_version,
        "model_version_data": model_version_data,
        "baseline_year": baseline_year,
        "run_id": run_id,
        "actual_results_df": actual_results_df,
    }
