# Contributing to unPHold

Contributions to unPHold are welcome, including bug reports, feature requests, documentation improvements, and code pull requests.

## Seeking Support

For questions about usage that aren't bug reports, please:

- First check the [documentation](https://unphold.readthedocs.io/en/latest/), which includes a description of the theory of unfolding and examples for different types of systems.
- Open a [GitHub issue](https://github.com/sabia-group/unPHold/issues/new) with the `question` label, so the discussion is visible to other users who may have the same question.
- For matters not suited to a public issue, you can reach the maintainers directly (see the Contact section of the README).

## Reporting Issues and Requesting Features

If you encounter a bug, unexpected behavior, or a problem with the documentation:

1. Check the [existing issues](https://github.com/sabia-group/unPHold/issues) to see if it has already been reported.
2. If not, [open a new issue](https://github.com/sabia-group/unPHold/issues/new) including:
    - Your environment details: operating system, Python version, and versions of `unPHold`, `phonopy`, `ase`, and `numpy`.
    - A brief description of the problem and the expected vs. actual behavior.
    - A minimal reproducible example (script and small input data, if applicable).
    - The full error traceback.

For feature requests, [open a new issue](https://github.com/sabia-group/unPHold/issues/new) describing the motivation, use case, and desired behavior.

## Contributing Changes

### 1. Development Setup

Fork the repository on GitHub, clone your fork, and install `unPHold` in editable mode with development and documentation dependencies:

```bash
git clone https://github.com/<your-username>/unPHold.git
cd unPHold
pip install -e ".[all]"
```

### 2. Code Style and Formatting

unPHold uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting (configured in `pyproject.toml`), and Google-style docstrings for API documentation. Before committing, run:

```bash
ruff format .
ruff check .
```

### 3. Running Tests

unPHold uses `pytest`. Run the test suite locally and add unit tests for any new functionality or bug fixes:

```bash
pytest tests/ -v
```

### 4. Building Documentation

Documentation is built with MkDocs (`mkdocs.yaml`). To preview documentation changes locally:

```bash
mkdocs serve
```

### 5. Submitting a Pull Request

1. Create a feature or fix branch from `main` (e.g., `git checkout -b fix/<short-description>`).
2. Make your changes, add or update tests and docstrings as needed, and ensure `ruff format --check .`, `ruff check .`, and `pytest` pass.
3. Push your branch to your fork and open a pull request against `main`. Please describe what the change does and why, and reference any related issue.
4. GitHub Actions will automatically run linting, formatting checks, and the test suite (across supported Python and phonopy versions). Please make sure these pass, or explain in the PR if a failure is expected and unrelated to your change.
5. A maintainer will review your PR and may ask for changes before merging.

By contributing, you agree that your contributions will be licensed under the MIT License, the same license as this project.

## Code of Conduct

All contributors and users are expected to interact respectfully and constructively in issues, pull requests, and discussions.
