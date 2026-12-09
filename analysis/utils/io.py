from pathlib import Path
import json
from typing import Any, Union

def load_json(path: Path) -> Any:
    """
    Loads a JSON file from the specified path.

    Args:
        path (Path): A Path representing the file path.

    Returns:
        Any: The data loaded from the JSON file.
    """
    return json.loads(path.read_text())

def save_json(path: Path, data: Any) -> None:
    """
    Saves data to a JSON file at the specified path.

    Args:
        path (Path): A Path representing the file path.
        data (Any): The data to be serialized and saved.
    """
    path.write_text(json.dumps(data, indent=4))

def maybe_make_dir(path: Union[Path, str]) -> Path:
    """
    Creates a directory at the specified path if it does not exist.

    Args:
        path (Union[Path, str]): A string or Path representing the directory path.

    Returns:
        Path: A Path object for the created or existing directory.
    """
    dir_path = Path(path)
    # Create the directory (and any parent directories) if it doesn't already exist
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path
