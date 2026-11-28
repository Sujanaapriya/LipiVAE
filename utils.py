import os
import json
import random
import time
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(prefer='auto'):
    if prefer == 'cpu':
        return torch.device('cpu')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_threads(n):
    if n and n > 0:
        torch.set_num_threads(n)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_vae(path, device='cpu'):
    from .models import ConditionalVAE
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck['args']
    model = ConditionalVAE(num_classes=ck['num_classes'], latent_dim=a['latent_dim']).to(device)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    return model, ck


def load_judge(path, device='cpu'):
    from .models import SmallCNN
    ck = torch.load(path, map_location=device, weights_only=False)
    model = SmallCNN(num_classes=ck['num_classes']).to(device)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    return model, ck


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t
