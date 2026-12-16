#!/usr/bin/env python

"""
Smoke tests the ability to detect if full model results exist for a scenario by
validating paths and checking Azure responses.

Usage:
    python tests/test_check_full_results.py [results_path]

    Optional arguments:
        results_path: Path to real scenario results for live testing
"""

# %%
import logging
import os
import sys

from azure.core.exceptions import ResourceNotFoundError
from fastcore import test as checks

from nhpy.utils import configure_logging, get_logger

# %%
# Validate imports before running tests
try:
    from nhpy.check_full_results import check_full_results
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("💡 Check that the nhpy package is installed")
    sys.exit(2)

# %%
# Get a logger for this module
configure_logging(level=logging.INFO)
logger = get_logger()


# %%
def test_environment_check():
    """Validates environment configuration for Azure access."""
    logger.info("🧪 Testing environment configuration...")

    required_vars = ["AZ_STORAGE_EP", "AZ_STORAGE_RESULTS"]
    missing = [var for var in required_vars if not os.getenv(var)]

    if missing:
        logger.info(f"  ⚠️  Missing environment variables: {missing}")
        logger.info("  💡 Set these in .env file for full testing")
    else:
        logger.info("  ✅ All required environment variables present")


# %%
def test_error_handling():
    """Tests error handling with invalid scenario paths."""
    logger.info("🧪 Testing error handling...")

    # Use fastcore.test's test_fail to validate exception raising
    checks.test_fail(
        lambda: check_full_results("invalid/path/format"), exc=ResourceNotFoundError
    )
    logger.info("  ✅ Invalid path ResourceNotFoundError correctly raised")


# %%
def test_path_validation():
    """Tests path validation with edge case inputs."""
    logger.info("🧪 Testing path validation...")

    # Test with empty string
    checks.test_fail(
        lambda: check_full_results(""), exc=(ValueError, TypeError), contains="path"
    )
    logger.info("  ✅ Empty path correctly rejected")

    # Test with None (will fail at _load_scenario_params, not type checking)
    checks.test_fail(
        lambda: check_full_results(None), exc=(ValueError, TypeError, AttributeError)
    )
    logger.info("  ✅ None path correctly rejected")


# %%
def test_public_api():
    """Verifies that public API functions are properly exported."""
    logger.info("🧪 Testing public API...")

    # Verify check_full_results is in __all__
    try:
        from nhpy.check_full_results import __all__  # noqa PLC0415

        assert "check_full_results" in __all__, "check_full_results should be in __all__"
        logger.info("  ✅ check_full_results properly exported")
    except ImportError:
        logger.info("  ⚠️  No __all__ defined in module")

    # Verify function signature
    import inspect  # noqa PLC0415

    sig = inspect.signature(check_full_results)
    params = list(sig.parameters.keys())
    expected_params = ["scenario_path", "account_url", "container_name"]

    checks.test_eq(params, expected_params)
    logger.info("  ✅ Function signature correct")


# %%
def test_real_path(results_path):
    """Tests check_full_results with a real results path.

    Args:
        results_path: Path to real scenario results
    """
    logger.info(f"🧪 Testing with real path: {results_path}")

    try:
        result = check_full_results(
            results_path,
            account_url=os.getenv("AZ_STORAGE_EP"),
            container_name=os.getenv("AZ_STORAGE_RESULTS"),
        )
        logger.info(f"  ✅ Real path check result: {result}")
        # Report if full results exist
        if result:
            logger.info("  ✅ Full model results exist for this scenario")
        else:
            logger.info("  ⚠️ Full model results do not exist for this scenario")
        return True
    except Exception as e:
        logger.error(f"  ❌ Error checking real path: {e}")
        return False


def main():
    """Runs all smoke tests and returns appropriate exit code."""
    logger.info("🚀 Running smoke tests for check_full_results module...\n")

    # Check for command line argument for real path testing
    real_path = None
    if len(sys.argv) > 1:
        real_path = sys.argv[1]

    try:
        test_environment_check()
        test_public_api()
        test_error_handling()
        test_path_validation()

        logger.info("\n🎉 All smoke tests passed!")

        # If real path provided, run real path test
        if real_path:
            logger.info("\n🧪 Running test with real path...")
            test_real_path(real_path)
        else:
            logger.info(
                "💡 To test with real Azure Storage, run: "
                "uv run python tests/test_check_full_results.py <path_to_results>"
            )

    except Exception as e:
        logger.error(f"\n❌ Test failed: {e}")
        logger.debug(f"Error details: {type(e).__name__}: {e}")
        return 1

    return 0


# %%
if __name__ == "__main__":
    sys.exit(main())
