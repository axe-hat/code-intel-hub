# Contributing to CodeIntelHub

Thanks for your interest in contributing!

## Getting Started

1. Fork the repo and clone your fork
2. Create a virtual environment: `python -m venv .venv && source .venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Run tests: `PYTHONPATH=. pytest tests/ -v`

## Making Changes

1. Create a feature branch: `git checkout -b feature/your-feature`
2. Make your changes
3. Add tests for new functionality
4. Run the test suite to make sure everything passes
5. Submit a PR with a clear description

## What to Contribute

- **New language support** for code chunking (JS/TS via tree-sitter, Go, Rust)
- **Better query routing** — improve keyword detection or add ML-based classification
- **More incident templates** — add realistic postmortem scenarios
- **UI improvements** — better code highlighting, file tree navigation
- **Evaluation improvements** — more Q&A pairs, better metrics
- **Documentation** — tutorials, examples, deployment guides

## Code Style

- Use type hints for function signatures
- Write docstrings for public functions
- Keep functions focused and under 50 lines where possible

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
