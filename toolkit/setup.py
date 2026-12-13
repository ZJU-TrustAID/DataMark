"""Install from the original toolkit/ directory using the chapter's metadata."""
import os
from pathlib import Path

from setuptools import setup

os.chdir(Path(__file__).resolve().parent.parent)
setup()
