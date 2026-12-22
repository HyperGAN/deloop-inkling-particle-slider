"""Local storage locations for the original training and analysis scripts.

The standalone demo and score audit in mini/ do not use these paths.
"""

import os
from pathlib import Path

RUNS = Path(os.environ.get("INKLING_RUNS_DIR", "runs")).expanduser().resolve()
BASE_DIR = Path(os.environ.get("INKLING_BASE_DIR", "unbound-v3")).expanduser().resolve()
RUN_LOG = RUNS / "LOG.md"
