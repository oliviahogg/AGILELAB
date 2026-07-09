# AGILELAB Static Experiment Analysis

This repository is the reusable analysis surface extracted from the wider `AGILELAB_for_repo` workspace.

## Repository Scope

The tracked contents are intentionally limited to:

- `NOTEBOOKS/`: top-level analysis notebooks
- `src/`: reusable Python helpers used by those notebooks
- `README.md`
- `pyproject.toml`
- `requirements.txt`
- `.gitignore`

Everything else in the original workspace is treated as local context or external dependency and is ignored by Git in this repo.

## Data Model

This repository does not ship a local `data/` directory.

Notebook workflows pull inputs from:

- SQL exports on the Ascension shared drive
- external local repositories referenced in notebook setup cells, especially `reactive_transport_streamline`

That means this repo is reproducible only when those external paths are configured correctly in each notebook's setup/config cells.

## Structure

```text
.
├── NOTEBOOKS/
├── src/
├── README.md
├── pyproject.toml
├── requirements.txt
└── .gitignore
```

## Installation

Create or activate a Python environment, then install the Python dependencies:

```bash
pip install -r requirements.txt
```

This installs the common notebook and library dependencies used in this repo. It does not install external repos such as `reactive_transport_streamline`.

## External Dependencies

Most notebooks expect access to:

- a local checkout of `reactive_transport_streamline`
- a local checkout of `static_experiments` (where notebook workflows reference shared helpers)
- shared-drive SQL export folders
- optional PyGCC resources used in some static leach notebooks

Those paths are configured in notebook setup cells rather than in package configuration.

## Current Reusable Python Surface

The `src/` package currently contains reusable helpers for:

- static experiment table preparation
- flush/leach recovery calculations
- flow-through data preparation
- kinetic parameter fitting

## Notes

- `SAMPLE_MANAGEMENT/` is intentionally excluded because it is already its own repository.
- Many notebooks are exploratory; the goal of this repo is to preserve usable analysis assets, not to pretend every notebook is a polished library entry point.