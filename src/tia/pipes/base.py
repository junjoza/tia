import sys
import time
from copy import deepcopy
from logging import Logger
from pathlib import Path
from typing import Callable, List, Optional, Tuple, TypeAlias

import pandas as pd

from tia.dataset.utils import normalize_doc

from .decorators import StepMetaData, get_step_metadata, is_step_function
from .args import PipeArgs
from tia.train.utils import get_console_width

FuncPipe: TypeAlias = Callable[..., Optional[Tuple[pd.DataFrame]]]
Step: TypeAlias = Tuple[FuncPipe, StepMetaData]


def get_dfs_len(dfs: Tuple[pd.DataFrame]) -> str:
    """
    Generate a formatted string showing the row count of multiple DataFrames.

    Args:
        dfs: Tuple of pandas DataFrames

    Returns:
        Formatted string with DataFrame indices and row counts
    """
    txt = ",".join(f"{i}: {len(df)} rows" for i, df in enumerate(dfs))

    return f"({txt[:-1]})"


class Pipeline:
    """
    Base pipeline class that automatically collects and executes step methods.

    Usage:
        class MyPipe(Pipeline):
            @step(index=1)
            def step_one(self, df):
                return df.dropna()

            @step(index=2, in_files=step1.csv, out_file='output.csv')
            def step_two(self, df):
                df['new_col'] = 'value'
                return df

        pipeline = MyPipe()
        pipeline.set_files('step_one', 'input.csv', 'step1.csv')
        pipeline.run()
    """

    def __init__(self, name, ctx: PipeArgs, prefix: str, *, logger: Optional[Logger], force=False):
        """
        Initialize the pipeline

        Args:
            logger (logging.Logger, optionla): Logger instance. If None create one.
        """
        self.name = name
        self.logger = logger

        # Pipe files
        self.ctx = ctx
        self.prefix = (
            f"{self.ctx.out_dir}/{prefix}-{self.ctx.src_lang}_{self.ctx.tgt_lang}"
        )

        self.steps = self._collect_steps()
        self._validate_steps_indices()

        if not force:
            return

        for _, info in self.steps:
            info.force = True

    def _collect_steps(self) -> List[Step]:
        """
        Collect all methods decorated with @step.

        Returns:
            List[Dict]: List of step information directionaries
        """
        steps = []

        for attr_name in dir(self):
            # Skip prinate methods
            if attr_name.startswith("_"):
                continue

            attr = getattr(self, attr_name)
            if is_step_function(attr):
                metadata = get_step_metadata(attr)
                steps.append((attr, metadata))

        # Sort by index
        steps.sort(key=lambda x: x[1].index)
        if steps[0][1].index == 0:
            raise ValueError("Steps should start from 1 not 0")
        return steps

    def _validate_steps_indices(self):
        """
        Validate that step indices are unique.
        """

        indices = [step[1].index for step in self.steps]
        if len(indices) != len(set(indices)):
            raise ValueError("Step indices must be unique")

    def set_files(
        self,
        step: str | int,
        *,
        input_files: Optional[tuple[str]] = None,
        output_files: Optional[tuple[str]] = None,
    ):
        """
        Set file paths for a specific step.

        Args:
            step (str | int): Step identifier
            input_files (Stepargs | List[StepArgs] Optional): Input csv file path
            output_file (StepArgs Optional): Output csv file path

        Raises:
            ValueError: If step name is not found
        """

        if input_files is not None and not isinstance(input_files, tuple):
            raise ValueError(
                f"'input_files' have a wrong type {type(input_files)} but expected {tuple}"
            )

        if output_files is not None and not isinstance(output_files, tuple):
            raise ValueError(
                f"'output_file' have a wrong type {type(output_files)} but expected <{tuple}>"
            )

        for _, step_info in self.steps:
            key = ""
            if isinstance(step, int):
                key = "index"
            elif isinstance(step, str):
                key = "name"
            else:
                raise ValueError(f"Unsupported type: {type(step)} for filtering")

            if getattr(step_info, key) == step:
                step_info.in_files = (
                    input_files if input_files is not None else step_info.in_files
                )
                step_info.out_files = (
                    output_files if output_files is not None else step_info.out_files
                )
                self.logger.info(
                    f"Set files for step '{step_info.name}': {step_info.in_files} -> {step_info.out_files}"
                )

                return

        raise ValueError(f"Step '{step}' not found")

    def update_step_args(self, step_name: str, *args, **kwargs):
        """
        Update the arguments and keyword arguments for a specific step.

        Args:
            step_name: Name of the step to update
            *args: Positional arguments to pass to the step
            **kwargs: Keyword arguments to pass to the step
        """
        for func, step_info in self.steps:
            if step_name != step_info.name:
                continue

            step_info.args = args if args is not None else step_info.args
            step_info.kwargs = kwargs if kwargs is not None else step_info.kwargs

            self.logger.info(f"Updated args/kwargs for step '{step_name}'.")

    def _validate_step_files(self):
        """
        Validate that all steps ahve file paths set.

        Raises:
            ValueError:
                - If any step is missing a file
                - If has invalid file extension
        """

        for _, step_info in self.steps:
            if not step_info.out_files and step_info.save:
                raise ValueError(f"Output file not set for step '{step_info.name}'")

            if (
                len(step_info.args) == 0
                and len(step_info.kwargs) == 0
                and not step_info.in_files
                and not step_info.pull_data
            ):
                raise ValueError(
                    f"Step '{step_info.name}' should have at least one input argument"
                )

    def _execute_step(
        self, step: Step, previous_output: Tuple[pd.DataFrame]
    ) -> Optional[pd.DataFrame]:
        """
        Execute a single step.

        Args:
            step_info (Dict): Step information dictionary

        Returns:
            pd.DataFrame: Output DataFrame

        Raises:
            FileNotFoundError: If input file doesn't exist
            Exception: If step execution fails
        """
        func, md = step
        index = md.index
        input_files = md.in_files or ()
        output_files = md.out_files

        self.logger.info(f"Step {index}: Starting '{md.name}'")

        if not md.force and output_files:
            all_outputs_exist = all(Path(file).exists() for file in output_files)

            if all_outputs_exist:
                self.logger.warning(
                    f"Step {index}: Output file(s) already exist. Skipping execution and loading cached data."
                )
                cached_results = []
                for file in output_files:
                    df = pd.read_csv(file)
                    cached_results.append(df)
                    self.logger.info(
                        f"Step {index}: Loaded {len(df)} rows from cached file ({file})"
                    )
                return tuple(cached_results)

        try:
            # Read input csv
            if md.pull_data:
                if len(previous_output) == 0:
                    raise ValueError(
                        f"Step {index} ({md.name}): pull_data=True but no previous_output available"
                    )

                dfs = previous_output
                self.logger.info(
                    f"Step {index}: Using data from previous step {get_dfs_len(dfs)}"
                )
            else:
                dfs = []
                # Check if input file exists
                for i, input_file in enumerate(input_files):
                    if not Path(input_file).exists():
                        raise FileNotFoundError(f"Input file not found: {input_file}")

                    dfs.append(pd.read_csv(input_file))
                    self.logger.info(
                        f"Step {index}: Loaded {len(dfs[-1])} rows from input file {i} ({input_file})"
                    )

            results = func(*dfs, *md.args, **md.kwargs)

            if results is not None and (
                not isinstance(results, Tuple) and not isinstance(results, pd.DataFrame)
            ):
                raise ValueError(
                    f"Return type for step '{func.__name__} is not DataFrame | None. Is ({type(results)})"
                )

            if not results:
                return ()

            if not md.save:
                return results if results else ()

            # Save output CSV
            # Create output directory if it doesn't exists
            if len(output_files) != len(results):
                raise ValueError(
                    f"Output files missmatch. Expected {len(output_files)} outputs but got {len(results)}"
                )
            for file, df in zip(output_files, results):
                output_path = Path(file).parent
                output_path.mkdir(parents=True, exist_ok=True)

                df.to_csv(file, index=True)
                self.logger.info(f"Step {index}: Saved {len(df)} row to {file}")

            return results

        except Exception as e:
            exc_type, exc_value, exc_traceback = sys.exc_info()
            tb_frame = exc_traceback.tb_frame
            self.logger.error(
                f"Step {index}: Error in '{md.name}:{tb_frame.f_lineno}': {str(e)}"
            )
            raise

    def visualize(self):
        """
        Print pipeline structure.
        """
        self.logger.info(f"Visualizing Pipeline: '{self.__class__.__name__}'")
        self.logger.info("=" * get_console_width())

        for step_func, step_info in self.steps:
            input_source = (
                "PREVIOUS STEP"
                if step_info.pull_data
                else (step_info.in_files or "NOT SET")
            )
            output_dest = step_info.out_files if step_info.save else "NOT SAVED"

            self.logger.info(f"Step {step_info.index}: {step_info.name}")
            if step_func.__doc__:
                self.logger.info(f"Description:\n{normalize_doc(step_func.__doc__)}")
            self.logger.info(f"  📥 Input: {input_source}")
            self.logger.info(f"  📤 Output: {output_dest}")
            self.logger.info(
                f"  ⚙️  Save: {step_info.save}, Pull Data: {step_info.pull_data}"
            )

            if step_info.args:
                self.logger.info(f"  📋 Args: {step_info.args}")
            if step_info.kwargs:
                self.logger.info(f"  📋 Kwargs: {step_info.kwargs}")

        self.logger.info("=" * get_console_width())
        time.sleep(1)

    def get_steps(self, *args: Tuple[int | str]) -> List[StepMetaData]:
        """
        Get information about a specific step.

        Args:
            args (Tuple[str | int]): Step identifier

        Returns:
            List[StepMetaData]: Step information
        """

        steps: List[StepMetaData] = []

        for value in args:
            key = ""
            if isinstance(value, int):
                key = "index"
            elif isinstance(value, str):
                key = "name"
            else:
                raise ValueError(f"Unsupported type: {type(value)} for filtering")

            for _, md in self.steps:
                if getattr(md, key) == value:
                    steps.append(deepcopy(md))
                    break
            else:
                raise ValueError(f"Couldn't find a step with index or name ={value}")
        return steps

    def get_all_steps(self) -> List[StepMetaData]:
        """
        Get list of all steps with their information.

        Return:
            List[StepMetaData]: List of step information.
        """

        return [deepcopy(md) for func, md in self.steps]

    def save_all_steps(self):
        """
        Save all steps of the pipeline
        """
        for _, step_info in self.steps:
            step_info.save = True

    def save_steps(self, *args: Tuple[int | str]):
        """
        Save specific steps of the pipeline

        Args:
            args (Tuple[str | int]): Step identifier
        """
        for value in args:
            key = ""
            if isinstance(value, int):
                key = "index"
            elif isinstance(value, str):
                key = "name"
            else:
                raise ValueError(f"Unsupported type: {type(value)} for filtering")

            for _, md in self.steps:
                if getattr(md, key) == value:
                    md.save = True
                    break
            else:
                raise ValueError(f"Couldn't find a step with index or name ={value}")

    def run(self):
        """
        Execute all steps in the pipeline.

        Raises:
            ValueError: If file valdiation fails
            Exception: If any step execution fails
        """
        self.logger.info(f"Starting pipline: {self.__class__.__name__}")

        # Validate all steps are file paths
        self._validate_step_files()

        self.logger.info(f"Total steps {len(self.steps)}")
        total_start_time = time.time()

        previous_output = None

        for i, step in enumerate(self.steps, 1):
            step_start_time = time.time()

            self.logger.info(
                f"Executing step {i}/{len(self.steps)} (Index: {step[1].index})"
            )

            try:
                previous_output = self._execute_step(step, previous_output)
                step_time = time.time() - step_start_time
                self.logger.info(f"Step completed in {step_time:.2f}s")

            except Exception as e:
                step_time = time.time() - step_start_time
                self.logger.error(f"Step failed after {step_time:.2f}s: {e}")
                raise

        total_time = time.time() - total_start_time
        self.logger.info(
            f"Pipeline '{self.__class__.__name__}' completed in {total_time:.2f}s!"
        )

    def get_last_ouput(self) -> str:
        _, last_step = self.steps[-1]
        return last_step.out_files
