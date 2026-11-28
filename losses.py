"""Loss functions for the three compared models.

  * CVAE        : BCE + KL                                     (alpha = beta = gamma = 1)
  * beta-VAE    : BCE + beta * KL                              (Higgins et al., 2017)
  * beta-TCVAE  : BCE + alpha * MI + beta * TC + gamma * DimKL (Chen et al., 2018)  <- proposed

The KL decomposition  E[KL(q(z|x)||p(z))] = MI + TC + DimKL  is estimated per minibatch with
Minibatch Weighted Sampling (MWS) or Minibatch Stratified Sampling (MSS).
"""
import math
import torch
import torch.nn.functional as F

LOG2PI = math.log(2 * math.pi)


def log_density_gaussian(x, mu, logvar):
    """Element-wise log N(x; mu, exp(logvar))."""
    return -0.5 * (LOG2PI + logvar + (x - mu) ** 2 * torch.exp(-logvar))


def matrix_log_density_gaussian(z, mu, logvar):
    """[i, k, j] = log q(z_ij | x_k) for every sample i, every encoder distribution k, every dim j."""
    return log_density_gaussian(z.unsqueeze(1), mu.unsqueeze(0), logvar.unsqueeze(0))


def log_importance_weight_matrix(batch_size, dataset_size, device):
    """Importance weights for Minibatch Stratified Sampling (Chen et al., 2018, Appendix C.2)."""
    N, M = dataset_size, batch_size - 1
    strat_weight = (N - M) / (N * M)
    W = torch.full((batch_size, batch_size), 1.0 / M, device=device)
    W.view(-1)[::M + 1] = 1.0 / N
    W.view(-1)[1::M + 1] = strat_weight
    W[M - 1, 0] = strat_weight
    return W.log()


def kl_decomposition(z, mu, logvar, dataset_size, estimator='mws'):
    """Return (MI, TC, DimKL) averaged over the batch."""
    B = z.size(0)
    log_q_zx = log_density_gaussian(z, mu, logvar).sum(1)                       # log q(z_i | x_i)
    log_pz = log_density_gaussian(z, torch.zeros_like(z), torch.zeros_like(z)).sum(1)
    mat = matrix_log_density_gaussian(z, mu, logvar)                             # B x B x D

    if estimator == 'mss':
        w = log_importance_weight_matrix(B, dataset_size, z.device)
        log_qz = torch.logsumexp(w + mat.sum(2), dim=1)
        log_prod_qzi = torch.logsumexp(w.unsqueeze(2) + mat, dim=1).sum(1)
    else:  # MWS
        norm = math.log(B * dataset_size)
        log_qz = torch.logsumexp(mat.sum(2), dim=1) - norm
        log_prod_qzi = (torch.logsumexp(mat, dim=1) - norm).sum(1)

    mi = (log_q_zx - log_qz).mean()
    tc = (log_qz - log_prod_qzi).mean()
    dim_kl = (log_prod_qzi - log_pz).mean()
    return mi, tc, dim_kl


def analytic_kl(mu, logvar):
    """KL(q(z|x) || N(0, I)) per sample, averaged over the batch."""
    return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)).mean()


def recon_bce(logits, x):
    """Bernoulli negative log-likelihood, summed over pixels, averaged over the batch."""
    return F.binary_cross_entropy_with_logits(logits, x, reduction='sum') / x.size(0)


def beta_schedule(step, warmup_steps, beta):
    """Linear warm-up of beta from 1 to its target value."""
    if warmup_steps <= 0:
        return beta
    return 1.0 + (beta - 1.0) * min(1.0, step / warmup_steps)


def compute_loss(model_type, logits, x, mu, logvar, z, dataset_size, beta=1.0,
                 alpha=1.0, gamma=1.0, estimator='mws'):
    """Return (loss, logs). `beta` should already include any warm-up."""
    rec = recon_bce(logits, x)
    kl = analytic_kl(mu, logvar)
    with torch.set_grad_enabled(model_type == 'betatcvae' and torch.is_grad_enabled()):
        mi, tc, dim_kl = kl_decomposition(z, mu, logvar, dataset_size, estimator)

    if model_type == 'cvae':
        loss = rec + kl
    elif model_type == 'betavae':
        loss = rec + beta * kl
    elif model_type == 'betatcvae':
        loss = rec + alpha * mi + beta * tc + gamma * dim_kl
    else:
        raise ValueError(model_type)

    logs = dict(loss=loss.item(), recon=rec.item(), kl=kl.item(),
                mi=mi.item(), tc=tc.item(), dim_kl=dim_kl.item(), beta=float(beta))
    return loss, logs
