#!/usr/bin/env python3
"""Representative extended-training check (PLAN.md Sec. 5.1 / 12 step 6).

Trains the most extreme representative point (MNIST d_F=4, repeat 0, the same
seed as the pilot/full run) for 150 epochs and reports the train loss and clean
test accuracy at checkpoints, to verify that the 50-epoch protocol is not
materially under-trained.  This is a diagnostic only; it does not replace the
frozen 50-epoch protocol used for the main figure.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
os.environ.setdefault("TMPDIR", os.path.join(ROOT, "tmp"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, "tmp", "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(ROOT, "tmp", "cache"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

import experiment as E  # noqa: E402


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = "MNIST"
    r = 0
    dF = 4.0
    train_x, train_y, test_x, test_y = E.load_dataset(ds)
    labels_np = train_y.numpy()
    init_seed = E.derive_seed("init", ds, r)
    data_seed = E.derive_seed("data", ds, r)
    cls_seed = E.derive_seed("cls", ds, r)

    t0 = time.time()
    model, traj = E.train_encoder(train_x, labels_np, dF, device, init_seed, data_seed, epochs=150)
    train_z = E.compute_embeddings(model, train_x, device)
    clf = E.fit_classifier(model, train_z, train_y, device, cls_seed)
    ev = E.evaluate_clean(model, clf, test_x, test_y, device)
    print(f"[extended_check] dF={dF} epochs=150 loss ep50={traj[49]:.4f} ep100={traj[99]:.4f} "
          f"ep150={traj[-1]:.4f} cleanAcc={ev['Acc']:.4f} Dp2={ev['Dplus2']:.4f} "
          f"Dm2={ev['Dminus2']:.4f} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[extended_check] loss traj ep25={traj[24]:.4f} ep50={traj[49]:.4f} "
          f"ep75={traj[74]:.4f} ep100={traj[99]:.4f} ep125={traj[124]:.4f} ep150={traj[149]:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
