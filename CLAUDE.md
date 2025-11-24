# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

TIA (Translation and Integrity Analysis) is a Python-based pipeline for cleaning and evaluating bilingual TED Talk descriptions. The project uses a custom decorator-based pipeline framework for sequential data processing.

## Development Commands

### Setup and Dependencies
```bash
# Initialize environment
conda activate master_tia

# Install all dependencies
uv sync

# Install with dev dependencies
uv sync --group dev

# Run the main CLI
uv run tia <src_csv> <tgt_csv> [options]
```

### Linting and Formatting
```bash
# Run linter
uv run ruff check src/

# Format code
uv run ruff format src/

# Check and fix linting issues
uv run ruff check --fix src/
```

### Running the Pipeline
```bash
# Basic usage
tia source.csv target.csv [src_lang] [tgt_lang]

# Full options
tia source.csv target.csv --index talk_id --column description --log_dir tia_logs --log-level info --save-progress
```

## Architecture Overview

### Pipeline Framework
The project uses a custom pipeline architecture where processing steps are defined using `@step` decorators. Each pipeline:
- Inherits from `src/tia/pipes/core/base.py:Pipeline`
- Defines steps with `@step(index=N)` decorators that specify execution order
- Automatically handles file I/O between steps using pandas DataFrames
- Saves intermediate results to `tia_logs/` directory

### Key Components

1. **Pipeline Core** (`src/tia/pipes/core/`)
   - `base.py`: Base Pipeline class implementing step execution logic
   - `decorators.py`: @step decorator for metadata attachment

2. **Description Pipeline** (`src/tia/pipes/description.py`)
   - Main pipeline combining all processing steps
   - Merges bilingual data, cleans text, segments sentences, evaluates quality

3. **Text Cleaners** (`src/tia/cleaner/description.py`)
   - Language-specific cleaning functions (clean_en_desc, clean_es_desc)
   - Removes credits, URLs, timestamps using regex patterns

4. **Evaluators** (`src/tia/evaluators/`)
   - `comet.py`: COMET-QE model for translation quality scoring
   - `validator.py`: Language validation utilities

5. **CLI Entry Point** (`src/tia/__init__.py`)
   - Contains main() function and command-line interface

## Important Conventions

### Code Style
- **Type hints required**: All functions must have type annotations
- **Dataclasses preferred**: Use for structured data (see Language, StepMetaData)
- **Modern Python**: Use match statements, type aliases, and Python 3.12+ features
- **Functional patterns**: Language-specific functions use factory pattern

### Pipeline Development
- Steps must use `@step(index=N)` decorator with sequential numbering
- Step methods should return pandas DataFrames
- Use self.logger for all logging within pipeline classes
- Save intermediate outputs using self._save_step_output()

### Dependencies
- **UV package manager**: Always use `uv run` to execute commands
- **spaCy models**: EN and ES models must be installed for NLP operations
- **COMET models**: Downloaded automatically on first use
- **No pip**: This project uses UV exclusively, not pip

### Testing and Validation
- Language detection uses langid library
- Text cleaning preserves original data in separate columns
- Pipeline automatically logs all operations to timestamped log files
