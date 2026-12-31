"""lossaudit: what does your loss function ask for?"""

from . import fixes, scan
from .core import BinaryReport, Report, ask, check, check_binary, flip_ratio

__version__ = "0.1.0"
__all__ = ["ask", "check", "check_binary", "flip_ratio", "fixes", "scan", "Report", "BinaryReport", "__version__"]
