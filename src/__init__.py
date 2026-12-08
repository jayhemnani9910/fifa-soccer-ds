"""Top-level package for FIFA Soccer DS analytics pipeline."""

import os
from importlib.metadata import PackageNotFoundError, version

# Ultralytics otherwise loads PyTorch checkpoints through unrestricted pickle.
# Deployments may opt out explicitly only for reviewed legacy checkpoints.
os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "true")

try:
    __version__ = version("fifa-soccer-ds-analytics")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "analytics",
    "calib",
    "data",
    "detect",
    "graph",
    "live",
    "models",
    "track",
    "utils",
]
