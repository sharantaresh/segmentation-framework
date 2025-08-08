from pathlib import Path

"""
Data module initialization.
This file makes the data directory a Python package.
"""


# Define the data directory path
DATA_DIR = Path(__file__).parent.absolute()

# You can add any package-level imports or variables here

__all__ = ['DATA_DIR']