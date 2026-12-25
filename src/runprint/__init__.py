"""
Runprint Package
================
Runprint is the project distribution package for QR.
Re-exports 100% of the QR API so `import runprint` and `import qr` stay identical.
"""

import qr
from qr import *  # noqa: F401, F403
from qr import __version__

__all__ = list(qr.__all__)
