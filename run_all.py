"""Run the whole Phase 3 pipeline in order (works on Windows, macOS and Linux).

    python run_all.py                 # main experiment: judge + CVAE + beta-VAE + beta-TCVAE + eval + OCR
    python run_all.py --sweep         # also train the beta sweep (beta = 2, 4, 10) for the trade-off plot
    python run_all.py --quick         # 2-minute smoke test on a small subset (checks your setup)

Finished checkpoints are skipped, so you can stop and re-run at any time.
"""
import argparse
import os
import subprocess
import sys
import time


def run(cmd):
    print('\n>>> ' + ' '.join(cmd), flush=True)
    t = time.time()
    subprocess.run([sys.executable] + cmd, check=True)
    print(f'<<< done in {(time.time() - t) / 60:.1f} min', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--beta', type=float, default=6.0)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--sweep', action='store_true')
    p.add_argument('--sweep_betas', type=float, nargs='+', default=[2, 4, 10])
    p.add_argument('--quick', action='store_true')
    p.add_argument('--skip_ocr', action='store_true')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--data_root', default='data/DevanagariHandwrittenCharacterDataset')
    args = p.parse_args()

    common = ['--data_root', args.data_root, '--threads', str(args.threads)]
    epochs = ['--epochs', '2', '--subset', '6000', '--warmup_epochs', '1'] if args.quick else \
             ['--epochs', str(args.epochs)]

    if not os.path.exists('checkpoints/judge.pt'):
        run(['train_judge.py', '--epochs', '1' if args.quick else '4'] + common)

    jobs = [('cvae', None, ''), ('betavae', args.beta, ''), ('betatcvae', args.beta, '')]
    if args.sweep:
        for b in args.sweep_betas:
            jobs += [('betavae', b, 'sweep'), ('betatcvae', b, 'sweep')]
    for model, beta, tag in jobs:
        name = model + (f'_b{beta:g}' if model != 'cvae' else '') + (f'_{tag}' if tag else '')
        if os.path.exists(f'checkpoints/{name}.pt'):
            print(f'skip {name} (checkpoint exists)')
            continue
        cmd = ['train.py', '--model', model] + epochs + common
        if beta is not None:
            cmd += ['--beta', str(beta)]
        if tag:
            cmd += ['--tag', tag]
        run(cmd)

    run(['evaluate.py'] + common + (['--fid_per_class', '20'] if args.quick else []))
    if not args.skip_ocr:
        ocr = ['ocr_experiment.py'] + common
        if args.quick:
            ocr += ['--epochs', '2', '--seeds', '0']
        run(ocr)
    print('\nAll done. See results/metrics.md, results/ocr_results.md and results/figures/.')


if __name__ == '__main__':
    main()
