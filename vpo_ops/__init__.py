"""Three-projection ghost detection for individual or batched exposures."""
from .core import Detector, detect_ghosts

__version__ = "0.2.0"
__all__ = ["Detector", "detect_ghosts"]
