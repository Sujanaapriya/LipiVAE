"""Evaluate every trained VAE checkpoint and produce the Phase 3 tables and figures.

Outputs
    results/metrics.csv, results/metrics.md          main comparison table
    results/details/<model>.json                     correlation / sensitivity matrices, latent map
    results/figures/*.png                            samples, traversals, heatmaps, curves
"""
import argparse
import glob
import json
import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lipivae.data import load_dhcd
from lipivae.attributes import measure_batch, residualise, ATTRIBUTE_NAMES
from lipivae.metrics import (reconstruction_metrics, encode_all, total_correlation, active_units,
                             gaussian_total_correlation,
                             correlation_matrix, correlation_gap, mig_score, judge_features,
                             frechet_distance, generate_balanced, class_consistency, decoder_latency)
from lipivae.models import count_params
from lipivae.utils import load_vae, load_judge, get_device, set_threads, save_json

FIG = 'results/figures'
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.grid': False})
PRETTY = {'cvae': 'CVAE (baseline)', 'betavae': 'β-VAE', 'betatcvae': 'β-TCVAE (LipiVAE)'}


def pretty(name, model_type, beta):
    base = PRETTY.get(model_type, model_type)
    return base if model_type == 'cvae' else f'{base}, β={beta:g}'


# ------------------------------------------------------------------ traversal sensitivity
@torch.no_grad()
def traversal_sensitivity(model, x, y, attr_std, device, n=300, span=2.0, seed=0):
    """S[j,k] = |mean change in attribute k| when latent dim j moves from -span to +span
    (others fixed at the posterior mean), in units of the attribute's std. Directly tests
    'one slider -> one style attribute'."""
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(x), size=min(n, len(x)), replace=False)
    xb = torch.from_numpy(x[idx]).unsqueeze(1).to(device)
    yb = torch.from_numpy(y[idx]).to(device)
    mu, _ = model.encode(xb, yb)
    D = mu.shape[1]
    S = np.zeros((D, len(ATTRIBUTE_NAMES)))
    for j in range(D):
        lo, hi = mu.clone(), mu.clone()
        lo[:, j], hi[:, j] = -span, span
        a_lo = measure_batch(model.decode(lo, yb).cpu().numpy())
        a_hi = measure_batch(model.decode(hi, yb).cpu().numpy())
        # signed mean change: a real style factor moves every image the same way,
        # while measurement jitter averages out
        S[j] = np.abs((a_hi - a_lo).mean(0)) / (attr_std + 1e-8)
    return S


def purity(S, active_mask):
    """For each active dim: share of its total effect that goes to its main attribute (1 = pure)."""
    rows = S[active_mask]
    if len(rows) == 0:
        return 0.0
    return float((rows.max(1) / (rows.sum(1) + 1e-8)).mean())


# ------------------------------------------------------------------ figures
def save_grid(imgs, nrow, path, title=None, row_labels=None, col_labels=None):
    n = len(imgs)
    ncol = int(np.ceil(n / nrow))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 0.75 + (0.9 if row_labels else 0), nrow * 0.75 + 0.5))
    axes = np.atleast_2d(axes)
    for i in range(nrow * ncol):
        ax = axes[i // ncol, i % ncol]
        ax.axis('off')
        if i < n:
            ax.imshow(imgs[i], cmap='gray', vmin=0, vmax=1)
    if row_labels:
        for r, lab in enumerate(row_labels):
            axes[r, 0].text(-6, 16, lab, ha='right', va='center', fontsize=8)
    if col_labels:
        for cidx, lab in enumerate(col_labels):
            axes[0, cidx].set_title(lab, fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


@torch.no_grad()
def traversal_figure(model, x_ref, y_ref, device, path, title, steps=9, span=3.0):
    xb = torch.from_numpy(x_ref[None, None]).to(device)
    yb = torch.tensor([y_ref], device=device)
    mu, _ = model.encode(xb, yb)
    vals = np.linspace(-span, span, steps)
    imgs = []
    for j in range(model.latent_dim):
        z = mu.repeat(steps, 1)
        z[:, j] = torch.tensor(vals, dtype=z.dtype, device=device)
        imgs.extend(model.decode(z, yb.repeat(steps)).cpu().numpy()[:, 0])
    save_grid(imgs, model.latent_dim, path, title,
              row_labels=[f'z{j + 1}' for j in range(model.latent_dim)],
              col_labels=[f'{v:+.1f}' for v in vals])


def heatmap(M, path, title, xlabels, ylabels, vmax=None):
    fig, ax = plt.subplots(figsize=(4.2, 4.6))
    im = ax.imshow(M, cmap='Greys', vmin=0, vmax=vmax or max(M.max(), 1e-6), aspect='auto')
    ax.set_xticks(range(len(xlabels))); ax.set_xticklabels(xlabels, rotation=30, ha='right')
    ax.set_yticks(range(len(ylabels))); ax.set_yticklabels(ylabels)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if M[i, j] > 0.6 * (vmax or M.max()) else 'black')
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def curves(histories, path):
    styles = ['-', '--', ':', '-.']
    markers = ['o', 's', '^', 'D', 'v', 'x']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for i, (label, h) in enumerate(histories.items()):
        ep = [r['epoch'] for r in h]
        kw = dict(color='black', linestyle=styles[i % 4], marker=markers[i % 6], markersize=3, label=label)
        axes[0].plot(ep, [r['test_recon'] for r in h], **kw)
        axes[1].plot(ep, [r['test_kl'] for r in h], **kw)
        axes[2].plot(ep, [r['test_tc'] for r in h], **kw)
    for ax, t in zip(axes, ['Test reconstruction (BCE)', 'Test KL', 'Test total correlation (MWS)']):
        ax.set_title(t); ax.set_xlabel('epoch')
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bar_summary(df, path):
    cols = [('tc_gauss', 'Total correlation ↓'), ('purity', 'Traversal purity ↑'),
            ('corr_gap', 'Correlation gap ↑'), ('ssim', 'SSIM ↑'), ('fid', 'FID ↓')]
    fig, axes = plt.subplots(1, len(cols), figsize=(3 * len(cols), 3.2))
    hatches = ['', '//', 'xx', '..', '\\\\', '++']
    for ax, (c, t) in zip(axes, cols):
        ax.bar(range(len(df)), df[c], color='white', edgecolor='black',
               hatch=None, linewidth=1)
        for k, patch in enumerate(ax.patches):
            patch.set_hatch(hatches[k % len(hatches)])
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df['label'], rotation=35, ha='right', fontsize=7)
        ax.set_title(t, fontsize=9)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sweep_plot(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for mt, ls, mk in [('betavae', '--', 's'), ('betatcvae', '-', 'o')]:
        d = df[df.model_type == mt].sort_values('beta')
        if len(d) < 2:
            continue
        axes[0].plot(d.beta, d.tc_gauss, color='black', ls=ls, marker=mk, label=PRETTY[mt])
        axes[1].plot(d.beta, d.ssim, color='black', ls=ls, marker=mk, label=PRETTY[mt])
    base = df[df.model_type == 'cvae']
    if len(base):
        axes[0].axhline(base.tc_gauss.iloc[0], color='gray', ls=':', label='CVAE')
        axes[1].axhline(base.ssim.iloc[0], color='gray', ls=':', label='CVAE')
    axes[0].set_title('Total correlation vs β (lower = more disentangled)'); axes[0].set_xlabel('β')
    axes[1].set_title('Reconstruction SSIM vs β (higher = sharper)'); axes[1].set_xlabel('β')
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt_dir', default='checkpoints')
    p.add_argument('--judge', default='checkpoints/judge.pt')
    p.add_argument('--data_root', default='data/DevanagariHandwrittenCharacterDataset')
    p.add_argument('--cache', default='data/dhcd_cache.npz')
    p.add_argument('--fid_per_class', type=int, default=100)
    p.add_argument('--traversal_class', type=int, default=0, help='class index for traversal figures (0 = ka)')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    set_threads(args.threads)
    device = get_device(args.device)
    os.makedirs(FIG, exist_ok=True)
    os.makedirs('results/details', exist_ok=True)

    data = load_dhcd(args.data_root, args.cache)
    x_te, y_te, K = data['x_test'], data['y_test'], data['num_classes']
    judge, jck = load_judge(args.judge, device)
    print(f'Judge CNN test accuracy: {jck["test_acc"]:.4f}')

    print('Measuring style attributes of real test images...')
    attrs_raw = measure_batch(x_te)
    attrs = residualise(attrs_raw, y_te)
    attr_std = attrs_raw.std(0)
    real_feats = judge_features(judge, x_te, device)

    ckpts = sorted(f for f in glob.glob(os.path.join(args.ckpt_dir, '*.pt')) if not f.endswith('judge.pt'))
    if not ckpts:
        raise SystemExit('No VAE checkpoints found. Run train.py first.')

    rows, histories = [], {}
    ref_idx = int(np.where(y_te == args.traversal_class)[0][0])
    for path in ckpts:
        model, ck = load_vae(path, device)
        a = ck['args']
        name, mt, beta = ck['name'], a['model'], a['beta']
        label = pretty(name, mt, beta) + (f" [{a['tag']}]" if a.get('tag') else '')
        print(f'\n=== {label} ({name}) ===')

        r = dict(name=name, label=label, model_type=mt, beta=beta if mt != 'cvae' else 1.0, tag=a.get('tag', ''))
        r.update(reconstruction_metrics(model, x_te, y_te, device))
        mu, logvar = encode_all(model, x_te, y_te, device)
        r.update(total_correlation(mu, logvar))          # MWS estimate (the quantity optimised)
        r['tc_gauss'] = gaussian_total_correlation(mu, logvar)
        r['active_units'] = active_units(mu)
        C = correlation_matrix(mu.numpy(), attrs)
        r['corr_gap'], gaps = correlation_gap(C)
        r['mig'], migs = mig_score(mu.numpy(), attrs)
        S = traversal_sensitivity(model, x_te, y_te, attr_std, device)
        active_mask = (mu.var(0) > 0.01).numpy()
        r['purity'] = purity(S, active_mask)

        gen, gen_y = generate_balanced(model, K, args.fid_per_class, device)
        r['fid'] = frechet_distance(real_feats, judge_features(judge, gen, device))
        r['class_consistency'] = class_consistency(judge, gen, gen_y, device)
        r.update(decoder_latency(model, device, K))
        r['params'] = count_params(model)
        r['train_time_min'] = ck.get('train_time_s', 0) / 60
        rows.append(r)
        histories[label] = ck['history']

        # latent map: which latent dim controls which attribute (used by the app / OCR experiment)
        latent_map = {}
        for k, an in enumerate(ATTRIBUTE_NAMES):
            j = int(np.argmax(S[:, k]))
            sign = float(np.sign(np.corrcoef(mu.numpy()[:, j], attrs[:, k])[0, 1]) or 1.0)
            latent_map[an] = dict(dim=j, sign=sign, sensitivity=float(S[j, k]), corr=float(C[j, k]))
        save_json(dict(metrics=r, corr_matrix=C.tolist(), sensitivity=S.tolist(), corr_gaps=gaps.tolist(),
                       mig_per_attribute=migs.tolist(), latent_map=latent_map,
                       active_mask=active_mask.tolist()), f'results/details/{name}.json')

        # figures
        ylabels = [f'z{j + 1}' + ('' if active_mask[j] else ' (inactive)') for j in range(len(C))]
        heatmap(C, f'{FIG}/corr_{name}.png', f'|corr(latent, style)|\n{label}', ATTRIBUTE_NAMES, ylabels, vmax=1.0)
        heatmap(S, f'{FIG}/sensitivity_{name}.png', f'Traversal sensitivity (attr. std)\n{label}',
                ATTRIBUTE_NAMES, ylabels)
        traversal_figure(model, x_te[ref_idx], int(y_te[ref_idx]), device, f'{FIG}/traversal_{name}.png',
                         f'Latent traversal: {label}  (class: {data["class_names"][args.traversal_class]})')
        show = list(range(0, K, max(1, K // 10)))[:10]
        imgs = [gen[np.where(gen_y == c)[0][i]][0] for c in show for i in range(8)]
        save_grid(imgs, len(show), f'{FIG}/samples_{name}.png', f'Random samples: {label}',
                  row_labels=[data['class_names'][c].replace('character_', '').replace('digit_', 'd') for c in show])
        for k, v in r.items():
            if isinstance(v, float):
                print(f'  {k:22s} {v:.4f}')

    df = pd.DataFrame(rows)
    order = {'cvae': 0, 'betavae': 1, 'betatcvae': 2}
    df = df.sort_values(by=['model_type', 'beta'], key=lambda s: s.map(order) if s.name == 'model_type' else s)
    df.to_csv('results/metrics.csv', index=False)

    show_cols = ['label', 'recon_bce', 'ssim', 'psnr', 'fid', 'class_consistency', 'tc_gauss', 'tc', 'mi', 'dim_kl',
                 'active_units', 'corr_gap', 'mig', 'purity', 'latency_ms_bs1', 'imgs_per_s_bs256', 'train_time_min']
    with open('results/metrics.md', 'w', encoding='utf-8') as f:
        f.write(df[show_cols].to_markdown(index=False, floatfmt='.4f'))
    print('\n' + df[show_cols].to_string(index=False))

    # real-data reference grid
    show = list(range(0, K, max(1, K // 10)))[:10]
    real_imgs = [x_te[np.where(y_te == c)[0][i]] for c in show for i in range(8)]
    save_grid(real_imgs, len(show), f'{FIG}/samples_real.png', 'Real test images')

    curves(histories, f'{FIG}/training_curves.png')
    main_df = df[df.tag == ''] if (df.tag == '').any() else df
    bar_summary(main_df, f'{FIG}/summary_bars.png')
    if len(df[df.model_type != 'cvae'].beta.unique()) > 1:
        sweep_plot(df, f'{FIG}/beta_sweep.png')
    print(f'\nSaved results/metrics.csv, results/metrics.md and figures in {FIG}/')


if __name__ == '__main__':
    main()
