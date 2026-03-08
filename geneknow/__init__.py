"""geneknow - Gene function discovery tool."""

__version__ = "0.1.0"
__author__ = "Hongpan Zhang"

# Main entry point
from geneknow.cli import main

# Configuration
from geneknow.core.config import CONFIG, CSV_HEADERS

# Version info
__all__ = ['main', 'CONFIG', 'CSV_HEADERS', '__version__']
