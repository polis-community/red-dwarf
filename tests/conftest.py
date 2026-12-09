import os
import platform
import sys

# numba's default threading layer segfaults when PaCMAP/LocalMAP run on Intel
# macOS (seen with numba 0.62.1). The workqueue layer works. This must be set
# before numba is imported. setdefault keeps any value the developer exported.
if sys.platform == "darwin" and platform.machine() == "x86_64":
    os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
