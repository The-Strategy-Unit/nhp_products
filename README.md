# NHP Products

This repository contains the Python code for generating various data science
products and outputs, to support use and development of the NHP model. It is
primarily for internal use, although we are sharing the code openly.

It is currently split into two main types of scripts: PRODUCTS and QA. We are
currently using Jupyter notebooks, although we are working to move away from
this.

Where functions are reusable across scripts, they have been extracted into the
`nhpy` package, which we also hope to split out into its own repo in future. The
`nhpy` package is for accessing, working with, and processing parameters, data,
and results files from the NHP model using Python.

For many of the scripts to work, you will need environment variables in a `.env`
file from a member of the Data Science team. The variables required are listed
in `SAMPLE.env`.

## Using this repository

We use `uv` for dependency management in this repository. The instructions in
this README will assume that you have this installed.

Scripts are likely to run faster if you are _not_ connected to the VPN.

## Utilities

### Check full results

This module checks if full model results exists for a specific scenario. Full
model results are required for the detailed results and detailed activity
avoided products. Check the `nhpy.check_full_results` module docstring for
usage.

### Run scenario with full results

This module takes the parameters file from an already completed model run, does
minor edits, and resubmits the params to the model API, this time with
`save_full_model_results` set to `True`. Check the `nhpy.run_full_results`
module docstring for usage.

### Produce custom detailed baseline (standard agg type)

This module produces a custom detailed baseline with custom age groups, length of stay
(LOS) groups, and also suppresses small numbers by grouping together rows where there are
counts of <5. Check the `nhpy.custom_baseline_standard` module docstring for usage.

## Pipeline

The `nhpy/pipeline.py` module streamlines generating detailed NHP model results
by integrating multiple functionalities into a single pipeline that handles
dependency installation, result verification, and processing. Successfully
tested with the following use cases:

- Results path that does not exist
- Results path that already has full results
- Results path that does not have full results

When the original scenario has no full results, the pipeline reads its
`full_results_copy` value from Azure Table Storage. If it is empty, the pipeline
runs a copy with full results enabled and records the new run ID on the original
scenario after verifying the copy's full results. The copy is a separate model
run with a new aggregated results path. Later pipeline runs use that path for
detailed results without submitting another model run.
The metadata is read from the model client's `modelruns` table in
`STORAGE_ACCOUNT`. A missing original metadata row or an unusable recorded copy
stops the pipeline before another model run is submitted.

Usage:

```bash
# Basic usage, saves to `nhpy/data`
uv run python -m nhpy.pipeline aggregated-model-results/v4.x/RXX/test/20250101_100000/
# save to selected path
uv run python -m nhpy.pipeline aggregated-model-results/v4.x/RXX/test/20250101_100000/ -o <results_path>
```

Optional arguments that have been added to main pipeline:

`--agg-type`: Options: `standard` and `hrg`. Defaults to `standard`. Changes aggregation columns and age_groups used in detailed results.

`--include-baseline`: Whether or not to include the (suppressed) baseline.

Example usage, running the hrg aggregation AND including the baseline:

```bash
uv run python -m  nhpy.pipeline --agg-type hrg --include-baseline aggregated-model-results/v4.x/RXX/test/20250101_100000/
```

```mermaid
---
config:
theme: redux
layout: dagre
look: classic
---
flowchart TD
    CheckOriginal{"Original scenario has full results?"}
    CheckOriginal -->|Yes| UseOriginal["Use original results path"]
    CheckOriginal -->|No| CheckCopy{"full_results_copy set on original row?"}
    CheckCopy -->|Yes| VerifyCopy{"Recorded copy valid and has full results?"}
    VerifyCopy -->|Yes| UseCopy["Use copy results path"]
    VerifyCopy -->|No| Stop["Stop; do not create another copy"]
    CheckCopy -->|No| RunCopy["Run and verify a copy with full results enabled"]
    RunCopy --> RecordCopy["Save copy run ID on original row"]
    RecordCopy --> UseCopy
    UseOriginal --> RunDetailed["Generate detailed results"]
    UseCopy --> RunDetailed
```

## Products

We have a number of products that are available on request. These are:

### Detailed results

This is the main nhpy pipeline - see above.

### Detailed activity avoided

Notebooks in `notebooks/PRODUCT_detailed_activity-avoided`.

- `national_activity_avoided` Databricks notebook was used to produce outputs
  feeding in to the calculation of cost savings from activity mitigation on a
  national level. Further details on this work to follow, when it is published.
- `detailed_activity-avoided` Jupyter notebook is a proof of concept and not
  currently in use, or kept updated. It is being kept in this repository so it
  can be built upon in future.
  [Further work on this is being planned](https://github.com/The-Strategy-Unit/nhp_planning/issues/162).

## Quality Assurance (QA)

These scripts are run on every model release, as part of the
[QA process](https://github.com/orgs/The-Strategy-Unit/projects/6).

### Detailed baseline

Jupyter notebook in `notebooks/QA_detailed-baseline` for generating more
detailed aggregations of the baseline data, which are used by users of the model
to reconcile model data with their own locally held data.

### Compare completed scenarios

Compare results and step counts from two completed runs for the same provider,
without submitting model runs or changing Azure data:

```bash
uv run python -m nhpy.qa.scenarios \
  aggregated-model-results/v6.1/RXX/source/20260101_100000 \
  aggregated-model-results/dev/RXX/source-testdev/20260102_100000 \
  --output-dir results/scenario-qa
```

Replace the fictitious provider and example paths. Authentication uses
`DefaultAzureCredential`; storage defaults to `AZ_STORAGE_EP` and
`AZ_STORAGE_RESULTS`. Run with `--help` for argument details.

Writes `QA_default_results_<date>.csv` and `QA_stepcounts_<date>.csv`, refusing
to overwrite existing files. The established QA aggregation is preserved:

- Default results sum category-level baselines and replicate means by dataset,
  point of delivery and measure.
- Step counts average raw rows across sites and replicates.

The CSVs include old/new values, signed differences, absolute percentage
differences and review flags. Default results compare baselines separately.
Missing categories remain missing; zero-to-nonzero percentages are undefined.
Malformed data, duplicate records and incomplete replicate coverage are rejected.

The CLI prints row counts by product and status. Exit codes are **0** for
unchanged values, **1** for exported comparisons requiring review, **2** for
errors and **130** for cancellation. Flags use exact equality and support human
review; they do not establish statistical significance or release acceptance.

For programmatic use, supply the chosen `old_path` and `new_path`, and a connected
Azure `ContainerClient` named `results_connection`. Add provider entries to
`results_dict` to combine multiple pairs into the same two CSVs:

```python
from nhpy.qa.scenarios import compare_scenarios, summarize_comparisons

results_dict = {"RXX": {"results_path": old_path, "new_results_path": new_path}}
reports = compare_scenarios(
    results_dict, "results/scenario-qa", container_client=results_connection
)
summary = summarize_comparisons(reports)
```

### Prerelease data checks

Compare OpenPlan model activity by provider and point of delivery, plus national
mitigator counts. Defaults to `dev` versus the latest release.

```bash
# Default: dev versus the latest release
uv run python -m nhpy.qa.data
# Select both release folders explicitly
uv run python -m nhpy.qa.data --base-version v6.0.0 --target-version v6.2.0 \
  --year 2024 --output-dir results/release-comparison
```

Select two different folders: `dev` or a release such as `v6.0.0`.
`--compare-version` remains an alias for `--target-version`; use only one.
Python callers can pass `base_version` and `target_version` to `run_qa_checks`;
existing arguments remain supported. See `--help` for other options.

Writes and verifies six dated CSVs: IP, OP, A&E and their mitigator comparisons.
Existing files are never overwritten. Use a fresh output directory for each run,
including retries after errors, which can leave partial output.
Exit codes: **0** match, **1** differences requiring review, **2** error,
**130** cancelled.

Includes datasets from both versions and reports coverage changes. Missing datasets
stay blank on the absent side; missing groups within a present dataset are zero.
OP mitigator measures without eligible rows also stay blank. Coverage changes and
unequal values require review.

Downloads only the needed columns, reuses file metadata, and processes up to four
files at once without queuing unlimited work. Activity and mitigators use the same
reads, with no temporary Parquet files saved.

For IP strategies, rates stay in their original order to avoid rounding differences.
More strategy rows therefore need more memory.

Run the data QA regression suite without Azure access:

```bash
uv sync --locked --extra dev
uv run --no-sync pytest -q tests/test_qa_data.py
```

## Running Tests

### Offline regression tests

GitHub Actions runs these checks on pull requests and pushes to `main`. Run
the same commands locally from the repository root with `uv` installed.

```bash
uv sync --locked --extra dev --python 3.14.2
uv run --no-sync pytest -q tests
uv run --no-sync ruff format --check nhpy/
uv run --no-sync ruff check nhpy/
uv run --no-sync ty check nhpy/
```

### Azure-capable smoke tests

Pytest skips the standalone smoke scripts. They can load `.env` and attempt
Azure authentication, including when no scenario path is supplied. Run them only
with configured credentials and authorisation for the Azure operations involved,
including any model submissions.

```bash
uv run --locked --extra dev python tests/test_check_full_results.py
uv run --locked --extra dev python tests/test_pipeline.py
```

### Optional Test Arguments

Some tests accept optional paths for live testing with real scenarios:

```bash
# Example testing with a real scenario path
uv run --locked --extra dev python tests/test_check_full_results.py aggregated-model-results/v4.x/RXX/test/20250101_100000/
```

## How to use the precommit hook

A precommit hook runs every time you commit files to git. We have set it up in
this repository to run basic formatting/linting and to strip outputs from
Jupyter notebooks, using `nbstripout`. This is required whilst we still have
notebooks in the repository. We will remove the precommit hook in future if it
causes issues, and once we productionise the notebooks into Python scripts.

1. Use the latest nhp_products environment to ensure you have `pre-commit`
   installed
1. run `pre-commit install` in terminal to set up the git hook scripts
1. Every time you commit to Git, the pre-commit hook should run the checks in
   `pre-commit-comfig.yaml` on the files you have staged. If files fail the
   pre-commit check, it should fix the errors automatically - you will have to
   repeat the commit step with the corrected files.

## Troubleshooting

If you have problems running code, you could:

* disconnect from the VPN and try again
* try VS Code in preference to Positron
* check .env values are correct
