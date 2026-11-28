"""Low-resource OCR experiment (hypothesis H4).

  1. keep only --per_class real training images per class (default 170 = 10%)
  2. train the OCR CNN on (a) real only, (b) real + synthetic from each VAE,
     (c) real + STYLE-TARGETED synthetic from beta-TCVAE (style dims spread uniformly)
  3. evaluate on the full untouched test set; report accuracy and macro P / R / F1 over seeds
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from lipivae.data import load_dhcd, low_resource_subset
from lipivae.utils import load_vae, get_device, set_threads, set_seed
from train_judge import train_classifier, predict


@torch.no_grad()
def synthesize(model, num_classes, per_class, device, seed, style_dims=None, span=2.5):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(num_classes).repeat_interleave(per_class)
    z = torch.randn(len(y), model.latent_dim, generator=g)
    if style_dims:   # spread the disentangled style factors evenly across their range
        for j in style_dims:
            z[:, j] = (torch.rand(len(y), generator=g) * 2 - 1) * span
    x = []
    for i in range(0, len(y), 1024):
        x.append(model.decode(z[i:i + 1024].to(device), y[i:i + 1024].to(device)).cpu())
    return torch.cat(x).numpy()[:, 0].astype(np.float32), y.numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--per_class', type=int, default=170)
    p.add_argument('--synth_per_class', type=int, default=170)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--ckpt_dir', default='checkpoints')
    p.add_argument('--include_tagged', action='store_true', help='also use beta-sweep checkpoints')
    p.add_argument('--data_root', default='data/DevanagariHandwrittenCharacterDataset')
    p.add_argument('--cache', default='data/dhcd_cache.npz')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    set_threads(args.threads)
    device = get_device(args.device)
    data = load_dhcd(args.data_root, args.cache)
    K, x_te, y_te = data['num_classes'], data['x_test'], data['y_test']

    ckpts = sorted(f for f in glob.glob(os.path.join(args.ckpt_dir, '*.pt')) if not f.endswith('judge.pt'))
    models = []
    for path in ckpts:
        m, ck = load_vae(path, device)
        if ck['args'].get('tag') and not args.include_tagged:
            continue
        models.append((ck['name'], ck['args']['model'], m))

    configs = [('Real only (low-resource)', None, None)]
    for name, mt, m in models:
        configs.append((f'Real + {name}', m, None))
        if mt == 'betatcvae':
            det = f'results/details/{name}.json'
            if os.path.exists(det):
                lm = json.load(open(det))['latent_map']
                dims = sorted({v['dim'] for v in lm.values()})
                configs.append((f'Real + {name} (style-targeted)', m, dims))

    rows = []
    for seed in args.seeds:
        x_lr, y_lr = low_resource_subset(data['x_train'], data['y_train'], args.per_class, seed)
        for label, m, dims in configs:
            set_seed(seed)
            if m is None:
                x_tr, y_tr = x_lr, y_lr
            else:
                xs, ys = synthesize(m, K, args.synth_per_class, device, seed, dims)
                x_tr, y_tr = np.concatenate([x_lr, xs]), np.concatenate([y_lr, ys])
            clf = train_classifier(x_tr, y_tr, x_te, y_te, K, args.epochs, device, seed=seed, verbose=False)
            pred = predict(clf, x_te, device)
            acc = accuracy_score(y_te, pred)
            pr, rc, f1, _ = precision_recall_fscore_support(y_te, pred, average='macro', zero_division=0)
            rows.append(dict(config=label, seed=seed, n_train=len(x_tr), accuracy=acc,
                             precision=pr, recall=rc, f1=f1))
            print(f'seed {seed} | {label:45s} | n={len(x_tr):6d} | acc {acc:.4f} | F1 {f1:.4f}')

    df = pd.DataFrame(rows)
    df.to_csv('results/ocr_runs.csv', index=False)
    agg = df.groupby('config', sort=False).agg(
        n_train=('n_train', 'first'),
        accuracy_mean=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'),
        precision_mean=('precision', 'mean'), recall_mean=('recall', 'mean'),
        f1_mean=('f1', 'mean'), f1_std=('f1', 'std')).reset_index()
    base = agg.loc[agg.config.str.startswith('Real only'), 'accuracy_mean'].iloc[0]
    agg['accuracy_gain_pts'] = (agg.accuracy_mean - base) * 100
    agg.to_csv('results/ocr_results.csv', index=False)
    with open('results/ocr_results.md', 'w', encoding='utf-8') as f:
        f.write(agg.to_markdown(index=False, floatfmt='.4f'))
    print('\n' + agg.to_string(index=False))


if __name__ == '__main__':
    main()
