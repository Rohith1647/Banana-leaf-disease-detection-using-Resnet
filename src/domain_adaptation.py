import torch
import torch.nn as nn
import torch.nn.functional as F


def supcon_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """
    Supervised Contrastive Loss (Khosla et al., NeurIPS 2020) on L2-normalized projections.
    features: (B, D) normalized vectors
    labels: (B,) integer class labels
    """
    device = features.device
    B = features.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=device)

    sim = torch.matmul(features, features.t()) / temperature  # (B, B)
    # For numerical stability
    sim_max, _ = torch.max(sim, dim=1, keepdim=True)
    logits = sim - sim_max.detach()

    labels = labels.contiguous().view(-1, 1)
    mask = torch.eq(labels, labels.t()).float().to(device)
    logits_mask = 1.0 - torch.eye(B, device=device)
    mask = mask * logits_mask

    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

    pos_per_row = mask.sum(dim=1)
    valid = pos_per_row > 0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=device)

    mean_log_prob_pos = (mask[valid] * log_prob[valid]).sum(dim=1) / pos_per_row[valid]
    return -mean_log_prob_pos.mean()


def prototype_loss(
    feat_norm: torch.Tensor,
    prototypes: torch.Tensor,
    labels: torch.Tensor,
    scale: float = 12.0,
) -> torch.Tensor:
    """Cosine prototype cross-entropy + intra-class compactness loss."""
    proto_norm = F.normalize(prototypes, dim=1)
    cos_sim = torch.matmul(feat_norm, proto_norm.t())
    ce = F.cross_entropy(scale * cos_sim, labels)
    target_proto = proto_norm[labels]
    compact = (1.0 - (feat_norm * target_proto).sum(dim=1)).mean()
    return ce + 0.25 * compact


def deep_coral_loss(
    source: torch.Tensor,
    target: torch.Tensor,
    target_weights: torch.Tensor = None,
) -> torch.Tensor:
    """
    Deep CORAL loss (Sun & Saenko, ECCV 2016) with optional target sample weights
    to suppress negative transfer from unknown target diseases.
    """
    d = source.size(1)
    ns = source.size(0)
    nt = target.size(0)
    if ns < 2 or nt < 2:
        return torch.tensor(0.0, device=source.device)

    # Source covariance
    xm = source.mean(dim=0, keepdim=True)
    xc = source - xm
    cs = (xc.t() @ xc) / (ns - 1)

    # Weighted target mean & covariance
    if target_weights is not None:
        w = target_weights.view(-1, 1)
        w = w / (w.sum() + 1e-8)
        tm = (w * target).sum(dim=0, keepdim=True)
        tc = target - tm
        # Effective sample denominator
        ct = (tc.t() @ (w * tc))
    else:
        tm = target.mean(dim=0, keepdim=True)
        tc = target - tm
        ct = (tc.t() @ tc) / (nt - 1)

    cov_diff = cs - ct
    mean_diff = xm - tm
    loss = (cov_diff.pow(2).sum()) / (4.0 * d * d) + 0.05 * (mean_diff.pow(2).mean())
    return loss


def mmd_rbf_loss(
    source: torch.Tensor,
    target: torch.Tensor,
    target_weights: torch.Tensor = None,
    sigmas=(0.5, 1.0, 2.0, 5.0, 10.0),
) -> torch.Tensor:
    """
    Multi-kernel RBF Maximum Mean Discrepancy (MMD) with optional target sample weights
    to minimize negative transfer from unknown target samples.
    """
    ns = source.size(0)
    nt = target.size(0)
    if ns < 2 or nt < 2:
        return torch.tensor(0.0, device=source.device)

    # Normalize features for stable RBF kernel scale
    s = F.normalize(source, dim=1)
    t = F.normalize(target, dim=1)

    def _pdist(a, b):
        aa = (a * a).sum(dim=1, keepdim=True)
        bb = (b * b).sum(dim=1, keepdim=True).t()
        return torch.clamp(aa + bb - 2.0 * (a @ b.t()), min=0.0)

    d_ss = _pdist(s, s)
    d_tt = _pdist(t, t)
    d_st = _pdist(s, t)

    if target_weights is not None:
        wt = target_weights.view(-1)
        wt = wt / (wt.sum() + 1e-8)
    else:
        wt = torch.full((nt,), 1.0 / nt, device=source.device)

    ws = torch.full((ns,), 1.0 / ns, device=source.device)

    loss = torch.tensor(0.0, device=source.device)
    for sigma in sigmas:
        gamma = 1.0 / (2.0 * sigma * sigma)
        k_ss = torch.exp(-gamma * d_ss)
        k_tt = torch.exp(-gamma * d_tt)
        k_st = torch.exp(-gamma * d_st)

        term_ss = ws @ k_ss @ ws
        term_tt = wt @ k_tt @ wt
        term_st = ws @ k_st @ wt
        loss = loss + (term_ss + term_tt - 2.0 * term_st)

    return loss / len(sigmas)


def compute_open_set_target_weights(
    logits: torch.Tensor,
    proto_cos: torch.Tensor,
    sharpness: float = 2.0,
) -> torch.Tensor:
    """
    Estimate 'knownness' weights for unlabeled target samples in [0.05, 1.0]:
    samples with low predictive entropy and high prototype cosine similarity get higher weight,
    suppressing unknown-disease samples during domain alignment to avoid negative transfer.
    """
    with torch.no_grad():
        probs = F.softmax(logits, dim=1)
        K = probs.size(1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
        norm_ent = entropy / torch.log(torch.tensor(float(K), device=logits.device))
        conf_w = torch.clamp(1.0 - norm_ent, min=0.0, max=1.0) ** sharpness

        max_cos, _ = proto_cos.max(dim=1)
        cos_w = torch.clamp((max_cos + 1.0) / 2.0, min=0.0, max=1.0) ** sharpness

        w = 0.5 * conf_w + 0.5 * cos_w
        return torch.clamp(w, min=0.05, max=1.0)

