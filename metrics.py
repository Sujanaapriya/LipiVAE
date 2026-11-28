"""Evaluation metrics for Phase 3."""
import time
import numpy as np
import torch
from scipy import linalg
from sklearn.metrics import mutual_info_score
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

from .losses import kl_decomposition, recon_bce, analytic_kl


# ---------------------------------------------------------------- reconstruction
@torch.no_grad()
def reconstruction_metrics(model, x, y, device, batch=512):
    """BCE, KL, SSIM and PSNR on the test set (decoding the posterior mean)."""
    bce, kl, ssim, psnr, n = 0.0, 0.0, [], [], 0
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).unsqueeze(1).to(device)
        yb = torch.from_numpy(y[i:i + batch]).to(device)
        mu, logvar = model.encode(xb, yb)
        logits = model.decode_logits(mu, yb)
        bce += recon_bce(logits, xb).item() * len(xb)
        kl += analytic_kl(mu, logvar).item() * len(xb)
        rec = torch.sigmoid(logits).cpu().numpy()[:, 0]
        for a, b in zip(xb.cpu().numpy()[:, 0], rec):
            ssim.append(structural_similarity(a, b, data_range=1.0))
            psnr.append(peak_signal_noise_ratio(a, b, data_range=1.0))
        n += len(xb)
    return dict(recon_bce=bce / n, kl=kl / n, ssim=float(np.mean(ssim)), psnr=float(np.mean(psnr)))


# ---------------------------------------------------------------- latent space
@torch.no_grad()
def encode_all(model, x, y, device, batch=1024):
    mus, logvars = [], []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).unsqueeze(1).to(device)
        yb = torch.from_numpy(y[i:i + batch]).to(device)
        mu, lv = model.encode(xb, yb)
        mus.append(mu.cpu())
        logvars.append(lv.cpu())
    return torch.cat(mus), torch.cat(logvars)


@torch.no_grad()
def total_correlation(mu, logvar, batch=1000, seed=0, estimator='mws'):
    """Average MWS/MSS estimate of MI, TC and dimension-wise KL over the given (test) set."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(mu), generator=g)
    mi_l, tc_l, dk_l = [], [], []
    for i in range(0, len(mu) - batch + 1, batch):
        idx = perm[i:i + batch]
        m, lv = mu[idx], logvar[idx]
        z = m + torch.exp(0.5 * lv) * torch.randn(m.shape, generator=g)
        mi, tc, dk = kl_decomposition(z, m, lv, dataset_size=len(mu), estimator=estimator)
        mi_l.append(mi.item()); tc_l.append(tc.item()); dk_l.append(dk.item())
    return dict(mi=float(np.mean(mi_l)), tc=float(np.mean(tc_l)), dim_kl=float(np.mean(dk_l)))


@torch.no_grad()
def gaussian_total_correlation(mu, logvar, seed=0, active_only=True):
    """TC of a Gaussian fitted to the aggregate posterior q(z):
        TC = 0.5 * (sum_j log Var(z_j) - log det Cov(z))
    It is 0 when the latent dimensions are uncorrelated and grows with entanglement.
    Unlike the minibatch estimator it has no large constant bias, so it is easy to compare."""
    g = torch.Generator().manual_seed(seed)
    z = (mu + torch.exp(0.5 * logvar) * torch.randn(mu.shape, generator=g)).double()
    if active_only:
        keep = mu.var(0) > 0.01
        if keep.sum() >= 2:
            z = z[:, keep]
    cov = torch.cov(z.T)
    sign, logdet = torch.linalg.slogdet(cov)
    return float(0.5 * (torch.log(torch.diag(cov)).sum() - logdet))


def active_units(mu, threshold=0.01):
    """Number of latent dims whose posterior mean varies across data (Burda et al., 2016)."""
    return int((mu.var(0) > threshold).sum().item())


def correlation_matrix(mu, attrs):
    """|Pearson correlation| between every latent dim (rows) and every attribute (cols)."""
    mu = np.asarray(mu)
    D, A = mu.shape[1], attrs.shape[1]
    C = np.zeros((D, A))
    for j in range(D):
        for k in range(A):
            if mu[:, j].std() < 1e-6:
                continue
            C[j, k] = abs(np.corrcoef(mu[:, j], attrs[:, k])[0, 1])
    return np.nan_to_num(C)


def correlation_gap(C):
    """For each attribute: (largest - second largest) |corr| over latent dims. Higher = more disentangled."""
    s = np.sort(C, axis=0)[::-1]
    gaps = s[0] - s[1]
    return float(gaps.mean()), gaps


def _discretize(v, bins=20):
    edges = np.histogram_bin_edges(v, bins=bins)
    return np.digitize(v, edges[1:-1])


def mig_score(mu, attrs, bins=20):
    """Mutual Information Gap using the measured style attributes as factors (Chen et al., 2018)."""
    mu = np.asarray(mu)
    D, A = mu.shape[1], attrs.shape[1]
    zd = [_discretize(mu[:, j], bins) for j in range(D)]
    out = []
    for k in range(A):
        ad = _discretize(attrs[:, k], bins)
        h = mutual_info_score(ad, ad)                        # entropy of the attribute
        mis = np.sort([mutual_info_score(zd[j], ad) for j in range(D)])[::-1]
        out.append((mis[0] - mis[1]) / max(h, 1e-8))
    return float(np.mean(out)), np.array(out)


# ---------------------------------------------------------------- sample quality
@torch.no_grad()
def judge_features(judge, x, device, batch=1024):
    feats = []
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(x[i:i + batch]).float()
        if xb.dim() == 3:
            xb = xb.unsqueeze(1)
        feats.append(judge.embed(xb.to(device)).cpu())
    return torch.cat(feats).numpy().astype(np.float64)


def frechet_distance(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1.dot(s2))
    if isinstance(covmean, tuple):          # older SciPy versions return (sqrtm, error)
        covmean = covmean[0]
    if not np.isfinite(covmean).all():
        eps = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + eps).dot(s2 + eps))
        covmean = covmean[0] if isinstance(covmean, tuple) else covmean
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


@torch.no_grad()
def generate_balanced(model, num_classes, per_class, device, seed=0, scale=1.0, batch=1024):
    g = torch.Generator(device='cpu').manual_seed(seed)
    labels = torch.arange(num_classes).repeat_interleave(per_class)
    out = []
    for i in range(0, len(labels), batch):
        yb = labels[i:i + batch]
        z = torch.randn(len(yb), model.latent_dim, generator=g) * scale
        out.append(model.decode(z.to(device), yb.to(device)).cpu())
    return torch.cat(out).numpy(), labels.numpy()


@torch.no_grad()
def class_consistency(judge, x, y, device, batch=1024):
    """Fraction of generated images that the judge CNN classifies as the requested character."""
    correct = 0
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(x[i:i + batch]).float().to(device)
        if xb.dim() == 3:
            xb = xb.unsqueeze(1)
        correct += (judge(xb).argmax(1).cpu().numpy() == y[i:i + batch]).sum()
    return float(correct / len(x))


# ---------------------------------------------------------------- speed
@torch.no_grad()
def decoder_latency(model, device, num_classes, reps=200, batch_sizes=(1, 256)):
    out = {}
    for bs in batch_sizes:
        y = torch.randint(0, num_classes, (bs,), device=device)
        z = torch.randn(bs, model.latent_dim, device=device)
        for _ in range(10):
            model.decode(z, y)
        r = reps if bs == 1 else max(10, reps // 10)
        t = time.perf_counter()
        for _ in range(r):
            model.decode(z, y)
        dt = (time.perf_counter() - t) / r
        out[f'latency_ms_bs{bs}'] = dt * 1000
        out[f'imgs_per_s_bs{bs}'] = bs / dt
    return out
