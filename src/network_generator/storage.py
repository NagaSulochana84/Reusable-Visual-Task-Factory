
"""
INNODATA Track 2
Module 1: Network Specification Storage

File: storage.py

Purpose:
Saves generated network specifications as JSON
and loads them whenever required.
"""

import json
from pathlib import Path


# Locate the main project directory automatically.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Default location for network specifications.
SPECIFICATION_DIR = (
    PROJECT_ROOT / "data" / "specifications"
)


def save_network(network, output_dir=None):
    """
    Saves one generated network as a JSON file.

    Args:
        network: Generated network dictionary.
        output_dir: Optional custom storage directory.

    Returns:
        Path of the saved JSON file.
    """

    # Select the storage directory.
    directory = (
        Path(output_dir)
        if output_dir is not None
        else SPECIFICATION_DIR
    )

    # Create the directory if it does not exist.
    directory.mkdir(parents=True, exist_ok=True)

    # Generate the filename using the network ID.
    filename = f"{network['network_id']}.json"

    file_path = directory / filename

    # Save the specification.
    with file_path.open("w", encoding="utf-8") as file:

        json.dump(
            network,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nNetwork specification saved: {file_path}")

    return file_path


def load_network(file_path):
    """
    Loads a previously saved network specification.

    Args:
        file_path: Path to the JSON file.

    Returns:
        Network specification dictionary.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Network specification not found: {file_path}"
        )

    with file_path.open("r", encoding="utf-8") as file:

        network = json.load(file)

    return network
