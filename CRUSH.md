# CRUSH.md: Development Guidelines for TIA Project

## Development Commands

### Setup and Dependencies
```bash
# Install dependencies
uv sync
uv sync --group dev

# Run main CLI
uv run tia <src_csv> <tgt_csv> [options]
```

### Linting and Testing
```bash
# Lint entire project
uv run ruff check src/

# Format code
uv run ruff format src/

# Fix linting issues
uv run ruff check --fix src/

# Run all tests (placeholder - confirm actual command)
uv run pytest tests/

# Run single test (replace with actual test path)
uv run pytest tests/test_specific_module.py::test_specific_function
```

## Code Style Guidelines

### General Conventions
- Python 3.12+ required
- Use type hints for ALL functions
- Prefer dataclasses for structured data
- Use modern Python features (match statements, type aliases)
- Follow functional programming patterns

### Imports and Naming
- Absolute imports preferred
- Use snake_case for functions and variables
- Use PascalCase for classes
- Avoid single-letter variable names
- Prefix private methods/attributes with underscore (_)

### Type Handling
- Always use type annotations
- Leverage typing module (Optional, Union, etc.)
- Use type hints for function parameters and return values
- Prefer concrete types over Any

### Error Handling
- Use specific exceptions
- Log errors using self.logger
- Provide context in exception messages
- Use try/except blocks for error-prone code

### Logging and Debugging
- Use self.logger for all logging
- Log at appropriate levels (info, warning, error)
- Save intermediate outputs with self._save_step_output()

### Pipeline Development
- Use @step(index=N) decorator for pipeline steps
- Steps must return pandas DataFrames
- Maintain sequential step numbering
- Preserve original data in separate columns

## Additional Notes
- UV package manager exclusively (no pip)
- spaCy and COMET models auto-downloaded
- Intermediate results saved in tia_logs/