"""Train the 'judge' CNN on the FULL real training set.

It is used only for evaluation:
  * its 128-d penultimate features replace Inception features for FID on 32x32 grayscale characters;
  * it checks whether generated samples are recognisable as the requested character.
"""
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lipivae.data import load_dhcd, to_tensor_dataset
from lipivae.models import SmallCNN
from lipivae.utils import set_seed, get_device, set_threads, save_json


def train_classifier(x_tr, y_tr, x_te, y_te, num_classes, epochs, device, seed=0, batch=128, lr=1e-3,
                     verbose=True, augment=True):
    """Shared training routine (also used by the OCR experiment)."""
    set_seed(seed)
    model = SmallCNN(num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(to_tensor_dataset(x_tr.astype(np.float32), y_tr), batch_size=batch, shuffle=True)
    for ep in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if augment:   # small random shifts, standard for OCR
                dx, dy = np.random.randint(-2, 3, 2)
                x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if verbose:
            acc = accuracy(model, x_te, y_te, device)
            print(f'  epoch {ep + 1}/{epochs}  test acc {acc:.4f}')
    return model


@torch.no_grad()
def predict(model, x, device, batch=1024):
    model.eval()
    preds = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).unsqueeze(1).to(device)
        preds.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def accuracy(model, x, y, device):
    return float((predict(model, x, device) == y).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--data_root', default='data/DevanagariHandwrittenCharacterDataset')
    p.add_argument('--cache', default='data/dhcd_cache.npz')
    p.add_argument('--out', default='checkpoints/judge.pt')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    set_threads(args.threads)
    device = get_device(args.device)
    data = load_dhcd(args.data_root, args.cache)
    print(f'Training judge CNN on {len(data["x_train"])} real images...')
    model = train_classifier(data['x_train'], data['y_train'], data['x_test'], data['y_test'],
                             data['num_classes'], args.epochs, device)
    acc = accuracy(model, data['x_test'], data['y_test'], device)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), num_classes=data['num_classes'], test_acc=acc), args.out)
    save_json(dict(judge_test_accuracy=acc), 'results/judge.json')
    print(f'Judge test accuracy: {acc:.4f}  -> saved {args.out}')


if __name__ == '__main__':
    main()
