"""Measure clean centroid separation and the components of within-class distance."""
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
CONFIG = HERE.parents[1] / 'config/figure8.json'


def within(z, groups):
    # Ordered distinct pairs for each class, with equal class weights.
    return torch.stack([2 * z[idx].var(0, correction=1).sum() for idx in groups]).mean().item()


@torch.inference_mode()
def measure(z, labels, head, tol):
    # All class score differences depend only on this row space. Project
    # normalized embeddings as they are, without normalizing a second time.
    z = z.double()
    w = head.fc.weight.double()
    contrasts = w[1:] - w[0]
    rank = int(torch.linalg.matrix_rank(contrasts))
    basis = torch.linalg.svd(contrasts, full_matrices=False).Vh[:rank]
    parallel = (z @ basis.T) @ basis
    orth = z - parallel
    err = float((orth @ contrasts.T).abs().max())
    assert err < tol
    groups = [torch.where(labels == k)[0] for k in range(len(w))]
    centers = torch.stack([z[idx].mean(0) for idx in groups])
    i, j = torch.triu_indices(len(w), len(w), 1)
    distances = (centers[i] - centers[j]).square().sum(1)
    k = int(distances.argmin())
    second = torch.stack([z[idx].square().sum(1).mean() for idx in groups])
    dm = (second[i] + second[j] - 2 * (centers[i] * centers[j]).sum(1)).mean()
    dp, along, across = (within(x, groups) for x in (z, parallel, orth))
    assert abs(dp - along - across) < tol
    return dict(Dm=float(dm), Dp=dp, min_sq=float(distances[k]), class_i=int(i[k]),
                class_j=int(j[k]), rank=rank, Dp_parallel=along, Dp_orthogonal=across,
                max_contrast_error=err)


def main(cfg):
    sys.path.insert(0, str(ROOT / cfg['loaders']))
    import image_core
    from image_attack import forward

    torch.set_num_threads(4)
    archive = ROOT / cfg['archive']
    reference = pd.read_csv(ROOT / cfg['reference']).query('eps == 0')
    keys = ['dataset', 'repeat', 'dF']
    rows = []
    for name in cfg['datasets']:
        _, _, x, y = image_core.load_dataset(archive / 'datasets', name)
        for repeat in cfg['repeats']:
            with np.load(archive / 'runs' / f'{name}_r{repeat}.npz') as run:
                for k, margin in enumerate(run['dF']):
                    encoder, head = image_core.load_model(archive / 'runs', name, repeat, k, 'cpu')
                    z, logits = forward(encoder, head, x)
                    acc = (logits.argmax(1) == y).double().mean().item()
                    metrics = measure(z, y, head, cfg['projection_atol'])
                    rows.append(dict(dataset=name, repeat=repeat, dF=margin, acc=acc, **metrics))
    frame = pd.DataFrame(rows)
    cols = ['acc', 'Dm', 'Dp', 'min_sq']
    old = reference.set_index(keys)[cols].sort_index()
    new = frame.set_index(keys)[cols].sort_index()
    assert old.index.equals(new.index) and new.index.is_unique
    np.testing.assert_allclose(new[cols[1:]], old[cols[1:]], atol=cfg['agreement_atol'], rtol=0)
    # Allow one prediction in 10,000 to change across CPU/GPU evaluation.
    # Keep the original accuracy for Fig. 8 and retain the CPU comparison.
    delta_counts = ((new.acc - old.acc) * len(y)).round().astype(int)
    print(delta_counts[delta_counts.ne(0)])
    assert delta_counts.abs().max() <= 1
    frame.rename(columns={'acc': 'acc_replay'}, inplace=True)
    frame = frame.merge(reference[keys + ['acc']], on=keys, validate='one_to_one')
    out = ROOT / cfg['data']
    out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out / 'clean_geometry.csv', index=False)
    meta = dict(script=str(HERE.relative_to(ROOT)), config=cfg, date=datetime.now().astimezone().isoformat(),
                numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__, device='cpu',
                margins=sorted(frame.dF.unique().tolist()), test_size=len(y),
                sampling='Fixed test sets and trained models. No optimization or random sampling.',
                max_abs_replay_error=(new-old).abs().max().to_dict(),
                max_contrast_error=frame.max_contrast_error.max())
    (out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(frame.groupby(['dataset', 'dF'])[cols + ['Dp_parallel', 'Dp_orthogonal']].mean())
    print(meta['max_abs_replay_error'], meta['max_contrast_error'])


if __name__ == '__main__':
    main(json.loads((Path(sys.argv[1]) if len(sys.argv) > 1 else CONFIG).read_text()))
