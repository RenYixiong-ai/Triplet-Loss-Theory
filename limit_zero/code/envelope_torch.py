"""PyTorch backend status (revision P0-S3).

The previous independent PyTorch re-implementation of the envelope diverged
from the NumPy version (region misclassifications and value differences on
the SAME inputs).  It has been RETIRED.

Policy: the single reference implementation of the zero-T envelope is the
NumPy float64 code in zero_T_core.envelope (validated by
test_envelope_regression.py against an independent scipy global reference,
120/120 points).  envelope_torch() therefore delegates to it.

Status of backends:
  * NumPy float64          : reference implementation, regression-tested.
  * PyTorch CPU/GPU        : NOT validated; the old divergent implementation
                             is removed.  Do not claim GPU equivalence.
  * float32                : not supported in the reference path; the old
                             float32 GPU path is retired.

The zero-T saddle solver (zero_T_core.ZeroTSolver) accepts use_torch only
for API compatibility and routes it to the same NumPy reference.
"""

from __future__ import annotations

import numpy as np

from zero_T_core import envelope as envelope_numpy

# note: torch is intentionally NOT imported here; the divergent port is gone.


def envelope_torch(zbar: np.ndarray, dF: float, c: float,
                   max_newton: int = 25, heavy: bool = False, **kw) -> dict:
    """Single-reference envelope (NumPy float64), shared by all backends."""
    return envelope_numpy(zbar, dF, c, max_newton=max_newton, heavy=heavy)
