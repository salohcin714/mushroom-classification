# Repository Guidelines

## Project Structure & Module Organization
- Code lives in the root-level `helpers/` package: `data.py` (ingest), `features.py` (preprocessing/SMOTE), `models.py` (classical ML pipelines), `pytorch_model.py` (MLP), `visualization.py` (plots), and `tuning*.py` (Optuna/skopt).
- Experiments run from `notebooks/analysis.ipynb`; the package is importable without manual `sys.path` tweaks.
- Raw data is under `data/` (`mushroom.csv`). Keep generated artifacts (plots, models) out of `helpers/` and under a new `outputs/` or `notebooks/` subfolder.

## Build, Test, and Development Commands
- Install deps with uv: `uv sync` (creates .venv from `pyproject.toml`).
- Install the local package (so `helpers` is importable from anywhere): `uv pip install -e .`
- Run the notebook: `uv run jupyter lab` then open `notebooks/analysis.ipynb`; execute cells in order.
- Lint: `uv run ruff check helpers notebooks` (use `--fix` cautiously).
- Format (if needed): `uv run ruff format helpers notebooks`.

## Coding Style & Naming Conventions
- Follow PEP 8, 4-space indents, type hints on public functions, and docstrings for non-trivial helpers.
- Prefer pure functions in `helpers`; keep notebook cells thin by calling package utilities.
- Name variables clearly (`df_train`, `X_val`), and keep model configs in dictionaries keyed by readable labels (as in `get_models`).

## Testing Guidelines
- No automated tests exist yet; when adding, colocate under `tests/` mirroring module paths and name files `test_<module>.py`.
- Use pytest; run with `uv run pytest`. Target fast, deterministic tests; mock file I/O and random seeds where possible.
- For notebooks, add smoke checks that import modules and run a tiny sample pipeline on a small slice of `mushroom.csv`.

## Commit & Pull Request Guidelines
- Small, focused commits with imperative titles (e.g., `Add SMOTE encoding pipeline`, `Refine ROC plotting`).
- Before opening a PR: ensure `uv run ruff check` passes, rerun notebook cells that changed, and note any generated artifacts excluded from Git.
- PR description should include: purpose, key changes, how to reproduce (commands/notebook cell ranges), and screenshots of new plots if relevant.
- Link related issues and call out breaking changes (data schema shifts, interface changes in `get_models`/`features`).
- Install git hooks once with `uv run pre-commit install` to auto-run Ruff and Black on staged files.
