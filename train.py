"""Train one of the three compared models.

Examples
    python train.py --model cvae
    python train.py --model betavae   --beta 6
    python train.py --model betatcvae --beta 6          # proposed LipiVAE
"""
import argparse
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

from lipivae.data import load_dhcd, to_tensor_dataset
from lipivae.models import ConditionalVAE, count_params
from lipivae.losses import compute_loss, beta_schedule
from lipivae.utils import set_seed, get_device, set_threads, save_json


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=['cvae', 'betavae', 'betatcvae'])
    p.add_argument('--beta', type=float, default=6.0)
    p.add_argument('--alpha', type=float, default=1.0)
    p.add_argument('--gamma', type=float, default=1.0)
    p.add_argument('--estimator', default='mws', choices=['mws', 'mss'])
    p.add_argument('--latent_dim', type=int, default=10)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--warmup_epochs', type=int, default=3)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--subset', type=int, default=0, help='use only N training images (quick tests)')
    p.add_argument('--data_root', default='data/DevanagariHandwrittenCharacterDataset')
    p.add_argument('--cache', default='data/dhcd_cache.npz')
    p.add_argument('--out_dir', default='checkpoints')
    p.add_argument('--tag', default='', help='name suffix, e.g. for beta sweeps')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--device', default='auto')
    return p.parse_args()


@torch.no_grad()
def evaluate_epoch(model, loader, args, device, dataset_size):
    model.eval()
    agg, n = {}, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, mu, logvar, z = model(x, y)
        _, logs = compute_loss(args.model, logits, x, mu, logvar, z, dataset_size,
                               beta=args.beta, alpha=args.alpha, gamma=args.gamma, estimator=args.estimator)
        for k, v in logs.items():
            agg[k] = agg.get(k, 0.0) + v * len(x)
        n += len(x)
    return {k: v / n for k, v in agg.items()}


def main():
    args = parse()
    set_seed(args.seed)
    set_threads(args.threads)
    device = get_device(args.device)

    data = load_dhcd(args.data_root, args.cache)
    x_tr, y_tr = data['x_train'], data['y_train']
    if args.subset:
        idx = np.random.RandomState(args.seed).permutation(len(x_tr))[:args.subset]
        x_tr, y_tr = x_tr[idx], y_tr[idx]
    train_loader = DataLoader(to_tensor_dataset(x_tr, y_tr), batch_size=args.batch_size,
                              shuffle=True, drop_last=True)
    test_loader = DataLoader(to_tensor_dataset(data['x_test'], data['y_test']), batch_size=1000,
                             shuffle=False, drop_last=True)
    N = len(x_tr)

    model = ConditionalVAE(num_classes=data['num_classes'], latent_dim=args.latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    name = args.model + (f'_b{args.beta:g}' if args.model != 'cvae' else '') + (f'_{args.tag}' if args.tag else '')
    print(f'[{name}] device={device} params={count_params(model):,} train={N} test={len(data["x_test"])}')

    steps_per_epoch = len(train_loader)
    warmup_steps = args.warmup_epochs * steps_per_epoch
    history, step, t0 = [], 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        agg, n, te = {}, 0, time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            beta_t = 1.0 if args.model == 'cvae' else beta_schedule(step, warmup_steps, args.beta)
            logits, mu, logvar, z = model(x, y)
            loss, logs = compute_loss(args.model, logits, x, mu, logvar, z, N, beta=beta_t,
                                      alpha=args.alpha, gamma=args.gamma, estimator=args.estimator)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v * len(x)
            n += len(x)
        train_logs = {f'train_{k}': v / n for k, v in agg.items()}
        test_logs = {f'test_{k}': v for k, v in evaluate_epoch(model, test_loader, args, device, len(data['x_test'])).items()}
        rec = dict(epoch=epoch, epoch_time_s=time.time() - te, **train_logs, **test_logs)
        history.append(rec)
        print(f'[{name}] epoch {epoch:02d}/{args.epochs} | loss {rec["train_loss"]:.2f} | recon {rec["train_recon"]:.2f} '
              f'| KL {rec["train_kl"]:.2f} | TC {rec["train_tc"]:.3f} | test recon {rec["test_recon"]:.2f} '
              f'| beta {rec["train_beta"]:.2f} | {rec["epoch_time_s"]:.0f}s')

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = os.path.join(args.out_dir, f'{name}.pt')
    torch.save(dict(state_dict=model.state_dict(), args=vars(args), name=name, num_classes=data['num_classes'],
                    history=history, train_time_s=time.time() - t0), ckpt)
    save_json(history, os.path.join('results', 'history', f'{name}.json'))
    print(f'[{name}] saved {ckpt}  (total {time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
