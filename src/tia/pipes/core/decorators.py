from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, TypeAlias, List

StepArgs: TypeAlias = str


@dataclass
class StepMetaData:
    name: str
    index: int
    in_files: Optional[Tuple[StepArgs]] = (None,)
    out_files: Optional[Tuple[StepArgs]] = (None,)
    save: bool = False
    force: bool = False
    pull_data: bool = False
    args: Optional[Tuple] = None
    kwargs: Optional[Dict] = None


def step(
    index: int,
    in_files: Optional[Tuple[StepArgs]] = None,
    out_files: Optional[Tuple[StepArgs]] = None,
    save: bool = False,
    force: bool = False,
    pull_data: bool = False,
    *args,
    **kwargs,
):
    """
    Docrator to mark methods as pipeline steps.

    Args:
        index (int): Execution order of the step
        in_files (str, optional): Input csv file path
        out_file (str, optional): Output csv file path

    Returns:
        Callable: Decorated function
    """

    def decorator(func: Callable) -> Callable:
        """
        Inner decorator function that attaches metadata to the step function.

        Args:
            func: Function to decorate

        Returns:
            Function with step metadata attached
        """
        func.__step_metadata__ = StepMetaData(
            name=func.__name__,
            index=index,
            in_files=in_files,
            out_files=out_files,
            save=save,
            pull_data=pull_data,
            force=force,
            args=args,
            kwargs=kwargs,
        )

        return func

    return decorator


def get_step_metadata(func: Callable) -> StepMetaData:
    """
    Get step metadata from a function.

    Args:
        func (Callable): The step function

    Returns:
        StepMetaData: Step metadata

    Raises:
        ValueError: If function is not a step
    """
    if not is_step_function(func):
        raise ValueError(f"Function '{func.__name__}' is not a step")
    return func.__step_metadata__


def is_step_function(func: Callable) -> bool:
    """
    Check if a function is a step function.

    Args:
        func (Callable): The function to check

    Returns:
        bool: True if the function is a Step
    """
    return hasattr(func, "__step_metadata__")
