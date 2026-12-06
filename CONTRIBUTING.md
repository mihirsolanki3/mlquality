# Contributing to MLQuality

Thank you for your interest in contributing to **MLQuality**!

## Development Setup

1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```
2. Install the package in editable mode with all optional and dev dependencies:
   ```bash
   pip install -e ".[all,dev]"
   ```

## Engineering Standards

- **Read-only by default:** Data quality analyzers must never silently mutate caller DataFrames.
- **No unnecessary copies:** Avoid copying large datasets when inspecting columns or running checks.
- **Transparent heuristics:** Statistical outlier detection and heuristic leakage checks must include clear caveats explaining what they measure.
- **Protect holdout sets:** Cross-validation and model comparison APIs must operate on development/training splits unless explicitly evaluating pre-fitted models on holdout data.
- **Type hints & docstrings:** All public classes and functions must include type annotations and clear docstrings.
- **Tests:** Every new feature or bug fix must include unit tests in `tests/`.

## Running Checks

```bash
pytest
ruff check .
mypy mlquality
python -m build
```

## Pull Request Process

1. Create a feature branch from `main`.
2. Add or update tests and documentation for your changes.
3. Ensure all checks (`pytest`, `ruff`, `mypy`) pass.
4. Open a concise pull request describing the motivation and changes.
