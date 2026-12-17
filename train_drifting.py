"""
Generative Modeling via Drifting — Single-file implementation
Based on: "Generative Modeling via Drifting" (Deng, Li, Li, Du, He, 2026)
arXiv: 2602.04770

Trains a one-step generator on 2D synthetic datasets using the drifting field
framework. The generator maps noise ε ~ N(0,I) to samples x = f_θ(ε), and the
drifting field V(x) = V⁺(x) - V⁻(x) guides the distribution toward the target.
"""

import argparse
import copy
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ---------------------------------------------------------------------------
# Synthetic datasets (2D)
# ---------------------------------------------------------------------------

def make_checkerboard(n: int, scale: float = 4.0) -> torch.Tensor:
    """Checkerboard distribution: uniform samples in alternating 1x1 squares."""
    samples = []
    while len(samples) < n:
        x = torch.rand(n) * scale - scale / 2
        y = torch.rand(n) * scale - scale / 2
        mask = ((x.floor() + y.floor()) % 2 == 0)
        pts = torch.stack([x[mask], y[mask]], dim=1)
        samples.append(pts)
    return torch.cat(samples, dim=0)[:n]


def make_swiss_roll(n: int, noise: float = 0.05) -> torch.Tensor:
    """2D Swiss roll (spiral)."""
    t = torch.linspace(1.5 * math.pi, 4.5 * math.pi, n)
    x = t * torch.cos(t) / (4.5 * math.pi)
    y = t * torch.sin(t) / (4.5 * math.pi)
    pts = torch.stack([x, y], dim=1)
    pts = pts + torch.randn_like(pts) * noise
    return pts


def make_moons(n: int, noise: float = 0.05) -> torch.Tensor:
    """Two interleaving half-circles."""
    n1 = n // 2
    n2 = n - n1
    theta1 = torch.linspace(0, math.pi, n1)
    theta2 = torch.linspace(0, math.pi, n2)
    x1 = torch.cos(theta1)
    y1 = torch.sin(theta1)
    x2 = 1.0 - torch.cos(theta2)
    y2 = 1.0 - torch.sin(theta2) - 0.5
    x = torch.cat([x1, x2])
    y = torch.cat([y1, y2])
    pts = torch.stack([x, y], dim=1)
    pts = pts + torch.randn_like(pts) * noise
    return pts


def make_rings(n: int, noise: float = 0.03) -> torch.Tensor:
    """Concentric rings."""
    samples = []
    per_ring = n // 3
    for r in [0.5, 1.0, 1.5]:
        theta = torch.rand(per_ring) * 2 * math.pi
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)
        pts = torch.stack([x, y], dim=1)
        pts = pts + torch.randn_like(pts) * noise
        samples.append(pts)
    return torch.cat(samples, dim=0)[:n]


def make_gaussian_mixture(n: int, n_components: int = 8, std: float = 0.05) -> torch.Tensor:
    """Mixture of Gaussians arranged in a circle."""
    per_comp = n // n_components
    samples = []
    for i in range(n_components):
        angle = 2 * math.pi * i / n_components
        cx, cy = math.cos(angle), math.sin(angle)
        pts = torch.randn(per_comp, 2) * std + torch.tensor([cx, cy])
        samples.append(pts)
    return torch.cat(samples, dim=0)[:n]


def make_pinwheel(n: int, n_blades: int = 5, noise: float = 0.02) -> torch.Tensor:
    """Pinwheel distribution — radial blades with a twist."""
    per_blade = n // n_blades
    samples = []
    for i in range(n_blades):
        angle_offset = 2 * math.pi * i / n_blades
        r = torch.rand(per_blade) * 0.8 + 0.2
        theta = r * 2.5 + angle_offset
        x = r * torch.cos(theta)
        y = r * torch.sin(theta)
        pts = torch.stack([x, y], dim=1)
        pts = pts + torch.randn_like(pts) * noise
        samples.append(pts)
    return torch.cat(samples, dim=0)[:n]


DATASETS = {
    "checkerboard": make_checkerboard,
    "swiss_roll": make_swiss_roll,
    "moons": make_moons,
    "rings": make_rings,
    "gaussian_mixture": make_gaussian_mixture,
    "pinwheel": make_pinwheel,
}


# ---------------------------------------------------------------------------
# Generator network (MLP)
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    """MLP generator: maps noise ε ∈ R^noise_dim → x ∈ R^2."""

    def __init__(self, noise_dim: int = 2, hidden_dim: int = 256, n_layers: int = 4):
        super().__init__()
        layers = [nn.Linear(noise_dim, hidden_dim), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        layers.append(nn.Linear(hidden_dim, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, eps: torch.Tensor) -> torch.Tensor:
        return self.net(eps)


class PhiNet(nn.Module):
    """Learnable feature map: R^2 → R^phi_dim for computing drifting field weights."""

    def __init__(self, phi_dim: int = 32, hidden_dim: int = 256, n_layers: int = 3,
                 normalize: bool = True):
        super().__init__()
        layers = [nn.Linear(2, hidden_dim), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        layers.append(nn.Linear(hidden_dim, phi_dim))
        self.net = nn.Sequential(*layers)
        self.normalize = normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        if self.normalize:
            h = h / (h.norm(dim=-1, keepdim=True) + 1e-8)
        return h


@torch.no_grad()
def update_ema(ema_model, model, decay):
    """Update EMA model parameters: p_ema ← decay * p_ema + (1 - decay) * p."""
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p, 1 - decay)


# ---------------------------------------------------------------------------
# Drifting field computation
# ---------------------------------------------------------------------------

def compute_drifting_field(
    x: torch.Tensor,          # [N, D] generated samples
    y_pos: torch.Tensor,      # [N_pos, D] real data samples
    y_neg: torch.Tensor,      # [N_neg, D] negative samples (= x, reused)
    tau: float = 0.1,
    unit_direction: bool = True,
    norm_dist: bool = False,
    **kwargs,
) -> torch.Tensor:
    """
    Compute drifting field V following Algorithm 2 of the paper.

    1. Compute pairwise distances to y_pos and y_neg
    2. Mask self-pairs in y_neg (since y_neg = x)
    3. Concatenate logits, normalize with sqrt(softmax_row * softmax_col)
    4. Cross-weight: W_pos *= A_neg.sum, W_neg *= A_pos.sum
    5. V = W_pos @ y_pos - W_neg @ y_neg

    Returns: V of shape [N, D]
    """
    N = x.shape[0]
    N_pos = y_pos.shape[0]
    N_neg = y_neg.shape[0]

    # Pairwise distances
    dist_pos = torch.cdist(x, y_pos)  # [N, N_pos]
    dist_neg = torch.cdist(x, y_neg)  # [N, N_neg]

    # Ignore self-pairs (y_neg is x)
    if N_neg == N:
        dist_neg = dist_neg + torch.eye(N, device=x.device) * 1e6

    # Optional feature normalization (Eq. 18-22)
    if norm_dist:
        D = x.shape[-1]
        # Eq. 21: S = (1/√D) * E[dist], with stop-gradient
        all_dist = torch.cat([dist_pos.reshape(-1), dist_neg.reshape(-1)])
        S = ((1.0 / math.sqrt(D)) * all_dist.mean()).detach().clamp(min=1e-8)
        dist_pos = dist_pos / S
        dist_neg = dist_neg / S
        tau_eff = tau * math.sqrt(D)
    else:
        tau_eff = tau

    # Compute logits
    logit_pos = -dist_pos / tau_eff  # [N, N_pos]
    logit_neg = -dist_neg / tau_eff  # [N, N_neg]

    # Concatenate for joint normalization
    logit = torch.cat([logit_pos, logit_neg], dim=1)  # [N, N_pos + N_neg]

    # Normalize along both dimensions: geometric mean
    A_row = logit.softmax(dim=-1)   # softmax over y (pos+neg)
    A_col = logit.softmax(dim=-2)   # softmax over x
    A = (A_row * A_col).sqrt()

    # Split back
    A_pos = A[:, :N_pos]   # [N, N_pos]
    A_neg = A[:, N_pos:]   # [N, N_neg]

    # Cross-weighting
    W_pos = A_pos * A_neg.sum(dim=1, keepdim=True)  # [N, N_pos]
    W_neg = A_neg * A_pos.sum(dim=1, keepdim=True)  # [N, N_neg]

    # Compute drift
    if unit_direction:
        # Normalize displacement vectors to unit length
        diff_pos = y_pos.unsqueeze(0) - x.unsqueeze(1)  # [N, N_pos, D]
        diff_neg = y_neg.unsqueeze(0) - x.unsqueeze(1)  # [N, N_neg, D]
        diff_pos = diff_pos / (diff_pos.norm(dim=-1, keepdim=True) + 1e-8)
        diff_neg = diff_neg / (diff_neg.norm(dim=-1, keepdim=True) + 1e-8)
        V = (W_pos.unsqueeze(-1) * diff_pos).sum(dim=1) - (W_neg.unsqueeze(-1) * diff_neg).sum(dim=1)
    else:
        V = W_pos @ y_pos - W_neg @ y_neg

    return V


def entropy_regularized_drifting(
    x: torch.Tensor,          # [N, D] generated samples
    y_pos: torch.Tensor,      # [N_pos, D] real data samples
    y_neg: torch.Tensor,      # [N_neg, D] negative samples (= x, reused)
    tau: float = 0.1,
    unit_direction: bool = True,
    norm_dist: bool = False,
    squared_dist: bool = False,
    **kwargs,
) -> torch.Tensor:
    """
    Simplified drifting field: single softmax with unit-direction displacements.

    Returns: V of shape [N, D]
    """
    N = x.shape[0]
    N_pos = y_pos.shape[0]
    N_neg = y_neg.shape[0]

    # Pairwise distances
    dist_pos = torch.cdist(x, y_pos)  # [N, N_pos]
    dist_neg = torch.cdist(x, y_neg)  # [N, N_neg]

    # Optional feature normalization (Eq. 18-22)
    if norm_dist:
        D = x.shape[-1]
        all_dist = torch.cat([dist_pos.reshape(-1), dist_neg.reshape(-1)])
        S = ((1.0 / math.sqrt(D)) * all_dist.mean()).detach().clamp(min=1e-8)
        dist_pos = dist_pos / S
        dist_neg = dist_neg / S
        tau_eff = tau * math.sqrt(D)
    else:
        tau_eff = tau


    diff_pos = y_pos.unsqueeze(0) - x.unsqueeze(1)  # [N, N_pos, D]
    diff_neg = y_neg.unsqueeze(0) - x.unsqueeze(1)  # [N, N_neg, D]
    dist_pos = diff_pos.norm(dim=-1)
    dist_neg = diff_neg.norm(dim=-1)

    if unit_direction:
        diff_pos = diff_pos / (dist_pos.unsqueeze(-1) + 1e-8)
        diff_neg = diff_neg / (dist_neg.unsqueeze(-1) + 1e-8)

    if squared_dist:
        log_K_pos = -dist_pos.square() * 2 / tau_eff  # [N, N_pos]
        log_K_neg = -dist_neg.square() * 2 / tau_eff  # [N, N_neg]
    else:
        log_K_pos = -dist_pos / tau_eff  # [N, N_pos]
        log_K_neg = -dist_neg / tau_eff  # [N, N_neg]

    W_pos = torch.softmax(log_K_pos, dim=1) # [N, N_pos]
    V = (W_pos.unsqueeze(-1) * diff_pos).sum(dim=1)

    W_neg = torch.softmax(log_K_neg, dim=1) # [N, N_neg]
    V = V - (W_neg.unsqueeze(-1) * diff_neg).sum(dim=1)

    return V


def sinkhorn_drifting(
    x: torch.Tensor,          # [N, D] generated samples
    y_pos: torch.Tensor,      # [N_pos, D] real data samples
    y_neg: torch.Tensor,      # [N_neg, D] negative samples (unused)
    tau: float = 0.1,
    sinkhorn_iters: int = 20,
    **kwargs,
) -> torch.Tensor:
    """
    Sinkhorn coupled drifting field (Section 6, Eqs. 25-27).

    Replaces the decoupled softmax weights with a joint Sinkhorn OT coupling.
    No repulsion term needed — marginal constraints in gamma handle it.

    Returns: V of shape [N, D]
    """
    N = x.shape[0]
    N_pos = y_pos.shape[0]
    N_neg = y_neg.shape[0]

    # Cost matrices
    C_pos = torch.cdist(x, y_pos)  # [N, N_pos]
    log_K_pos = -C_pos / tau

    C_neg = torch.cdist(x, y_neg)  # [N, N_neg]
    log_K_neg = -C_neg / tau

    # Log-domain Sinkhorn for positive coupling (x -> y_pos)
    log_u = torch.zeros(N, device=x.device)
    log_v = torch.zeros(N_pos, device=x.device)
    log_mu = math.log(1.0 / N)
    log_nu = math.log(1.0 / N_pos)

    for _ in range(sinkhorn_iters):
        log_u = log_mu - torch.logsumexp(log_K_pos + log_v.unsqueeze(0), dim=1)
        log_v = log_nu - torch.logsumexp(log_K_pos + log_u.unsqueeze(1), dim=0)

    # Log-domain Sinkhorn for negative coupling (x -> y_neg)
    log_s = torch.zeros(N, device=x.device)
    log_t = torch.zeros(N_neg, device=x.device)
    log_mu_neg = math.log(1.0 / N)
    log_nu_neg = math.log(1.0 / N_neg)

    for _ in range(sinkhorn_iters):
        log_s = log_mu_neg - torch.logsumexp(log_K_neg + log_t.unsqueeze(0), dim=1)
        log_t = log_nu_neg - torch.logsumexp(log_K_neg + log_s.unsqueeze(1), dim=0)

    # Row-normalized couplings (barycentric weights)
    gamma_pos = torch.softmax(log_u[:, None] + log_K_pos + log_v[None, :], dim=1)  # [N, N_pos]
    gamma_neg = torch.softmax(log_s[:, None] + log_K_neg + log_t[None, :], dim=1)  # [N, N_neg]

    # Barycentric projection: gamma [N, N_pos] @ y_pos [N_pos, D] -> [N, D]
    diff_pos = y_pos.unsqueeze(0) - x.unsqueeze(1)  # [N, N_pos, D]
    diff_neg = y_neg.unsqueeze(0) - x.unsqueeze(1)  # [N, N_neg, D]
    #V_pos = (gamma_pos.detach().unsqueeze(-1) * diff_pos).sum(1)  # [N, D]
    #V_neg = (gamma_neg.detach().unsqueeze(-1) * diff_neg).sum(1)  # [N, D]
    V_pos = gamma_pos @ y_pos
    V_neg = gamma_neg @ y_neg
    V = V_pos - V_neg

    return V


# ---------------------------------------------------------------------------
# Phi loss functions (Direction 3: DV, Direction 5: Contrastive)
# ---------------------------------------------------------------------------

def compute_witness(phi_x, phi_y, phi_z, tau):
    """
    Compute entropy-regularized witness Φ_φ(x) for each query point.

    Args:
        phi_x: [B, F] query points in phi-space
        phi_y: [N, F] data points in phi-space
        phi_z: [M, F] generated points in phi-space
        tau: temperature

    Returns: [B] witness values
    """
    # s_φ(x, y) = -||φ(x) - φ(y)||
    dist_pos = torch.cdist(phi_x, phi_y)  # [B, N]
    dist_neg = torch.cdist(phi_x, phi_z)  # [B, M]

    log_K_pos = -dist_pos / tau  # [B, N]
    log_K_neg = -dist_neg / tau  # [B, M]

    # LSE_τ = τ * logsumexp(s/τ) - τ * log(K)  (centered version)
    lse_pos = tau * (torch.logsumexp(log_K_pos, dim=1) - math.log(phi_y.shape[0]))
    lse_neg = tau * (torch.logsumexp(log_K_neg, dim=1) - math.log(phi_z.shape[0]))

    return lse_pos - lse_neg  # [B]


def compute_phi_loss_dv(phi, x, y_pos, y_neg, tau):
    """
    Donsker-Varadhan phi loss (Direction 3).
    Bounded by τ * D_KL(p||q). Prevents Prop 4 exploit via log-partition.
    Returns negative loss (to minimize, since we maximize L_φ).
    """
    phi_x = phi(x)        # [M, F] generated (query for Φ at generated points)
    phi_yp = phi(y_pos)   # [N, F] data
    phi_yn = phi(y_neg)   # [M', F] negative (= x detached, or EMA)

    # Witness at data points: Φ_φ(y_j)
    Phi_data = compute_witness(phi_yp, phi_yp, phi_yn, tau)  # [N]

    # Witness at generated points: Φ_φ(z_k)
    Phi_gen = compute_witness(phi_x, phi_yp, phi_yn, tau)   # [M]

    # DV objective: E_p[Φ] - τ log E_q[exp(Φ/τ)]
    term1 = Phi_data.mean()
    term2 = tau * (torch.logsumexp(Phi_gen / tau, dim=0) - math.log(Phi_gen.shape[0]))

    L_phi = term1 - term2
    return -L_phi  # negate to minimize


def compute_phi_loss_contrastive(phi, x, y_pos, y_neg, tau):
    """
    Contrastive phi loss (Direction 5).
    Bounded in [-log(N+M), 0]. Single joint partition function.
    Returns negative loss (to minimize, since we maximize L_φ).
    """
    phi_x = phi(x)        # [B, F]
    phi_yp = phi(y_pos)   # [N, F]
    phi_yn = phi(y_neg)   # [M, F]

    # Similarities to all candidates
    phi_all = torch.cat([phi_yp, phi_yn], dim=0)  # [N+M, F]
    sim = -torch.cdist(phi_x, phi_all) / tau       # [B, N+M]

    N = y_pos.shape[0]
    # Log-probability of data candidates under joint softmax
    log_Z = torch.logsumexp(sim, dim=1, keepdim=True)  # [B, 1]
    log_probs = sim[:, :N] - log_Z                      # [B, N]

    L_phi = log_probs.mean()  # average over all (x, y_j) pairs
    return -L_phi  # negate to minimize


def compute_phi_loss_pos_witness(phi, x, y_pos, y_neg, tau):
    """
    Positive witness phi loss: maximize witness at data points.
    Trains phi so real data has high witness values.
    """
    phi_yp = phi(y_pos)   # [N, F] data
    phi_yn = phi(y_neg)   # [M', F] negative

    # Witness at data points: expected to be positive
    Phi_data = compute_witness(phi_yp, phi_yp, phi_yn, tau)  # [N]

    # Maximize Φ(data) → negate to minimize
    return -Phi_data.mean()


def compute_phi_loss_witness(phi, x, y_pos, y_neg, tau):
    """
    Total witness phi loss: maximize Φ(data) - Φ(gen).
    Combines pos_witness (push Φ up at data) and neg_witness (push Φ down at gen).
    """
    phi_x = phi(x)        # [M, F] generated
    phi_yp = phi(y_pos)   # [N, F] data
    phi_yn = phi(y_neg)   # [M', F] negative

    Phi_data = compute_witness(phi_yp, phi_yp, phi_yn, tau)  # [N]
    Phi_gen = compute_witness(phi_x, phi_yp, phi_yn, tau)    # [M]

    # Maximize E_p[Φ] - E_q[Φ]
    return -(Phi_data.mean() - Phi_gen.mean())


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def plot_training_state(
    real_data: np.ndarray,
    gen_samples: np.ndarray,
    V_field: np.ndarray | None,
    losses: list[float],
    step: int,
    total_steps: int,
    dataset_name: str,
    save_path: str,
    phi_gen_samples: np.ndarray | None = None,
    phi_real_data: np.ndarray | None = None,
):
    """Create a 2x2 figure: generated vs real, drift vectors (or phi-space), loss curve, histogram."""

    fig = plt.figure(figsize=(14, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.3, wspace=0.3)

    # --- Panel 1: Real vs Generated scatter ---
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(real_data[:, 0], real_data[:, 1], s=2, alpha=0.4, c="blue", label="Real")
    ax1.scatter(gen_samples[:, 0], gen_samples[:, 1], s=2, alpha=0.4, c="red", label="Generated")
    ax1.set_title(f"Step {step}/{total_steps}")
    ax1.legend(loc="upper right", markerscale=4)
    ax1.set_aspect("equal")
    lim = max(abs(real_data).max(), abs(gen_samples).max()) * 1.1
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")

    # --- Panel 2: Drifting field (quiver) OR phi-space scatter ---
    ax2 = fig.add_subplot(gs[0, 1])
    if phi_gen_samples is not None and phi_real_data is not None:
        # Show phi-space distribution
        ax2.scatter(phi_real_data[:, 0], phi_real_data[:, 1], s=2, alpha=0.4, c="blue", label="φ(Real)")
        ax2.scatter(phi_gen_samples[:, 0], phi_gen_samples[:, 1], s=2, alpha=0.4, c="red", label="φ(Gen)")
        phi_d = phi_gen_samples.shape[1]
        title_suffix = f"dim={phi_d}" if phi_d == 2 else f"first 2 of {phi_d}d"
        ax2.set_title(f"φ-space ({title_suffix})  |  Step {step}")
        ax2.legend(loc="upper right", markerscale=4)
        ax2.set_aspect("equal")
        phi_all = np.concatenate([phi_real_data, phi_gen_samples])
        phi_cx, phi_cy = phi_all[:, 0].mean(), phi_all[:, 1].mean()
        phi_spread = max(np.abs(phi_all[:, 0] - phi_cx).max(),
                         np.abs(phi_all[:, 1] - phi_cy).max(), 0.1) * 1.1
        ax2.set_xlim(phi_cx - phi_spread, phi_cx + phi_spread)
        ax2.set_ylim(phi_cy - phi_spread, phi_cy + phi_spread)
        ax2.set_xlabel("φ₁")
        ax2.set_ylabel("φ₂")
    elif V_field is not None:
        magnitudes = np.linalg.norm(V_field, axis=1)
        idx = np.random.choice(len(gen_samples), min(500, len(gen_samples)), replace=False)
        ax2.quiver(
            gen_samples[idx, 0], gen_samples[idx, 1],
            V_field[idx, 0], V_field[idx, 1],
            magnitudes[idx], cmap="coolwarm", alpha=0.7, scale=None,
        )
        ax2.set_title(f"Drifting Field V(x)  |  mean |V| = {magnitudes.mean():.4f}")
        ax2.set_aspect("equal")
        ax2.set_xlim(-lim, lim)
        ax2.set_ylim(-lim, lim)
        ax2.set_xlabel("x")
        ax2.set_ylabel("y")
    else:
        ax2.set_title("Drifting Field (N/A)")
        ax2.set_aspect("equal")

    # --- Panel 3: Loss curve ---
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(losses, linewidth=0.8)
    ax3.set_title("Training Loss (||V(x)||²)")
    ax3.set_xlabel("Step")
    ax3.set_ylabel("Loss")
    ax3.set_yscale("log")
    ax3.grid(True, alpha=0.3)

    # --- Panel 4: 2D density comparison (histogram) ---
    ax4 = fig.add_subplot(gs[1, 1])
    nbins = 60
    # Real data density
    ax4.hist2d(gen_samples[:, 0], gen_samples[:, 1], bins=nbins,
               range=[[-lim, lim], [-lim, lim]], cmap="Reds", alpha=0.9)
    # Overlay real data contour
    H, xe, ye = np.histogram2d(real_data[:, 0], real_data[:, 1], bins=nbins,
                                range=[[-lim, lim], [-lim, lim]])
    ax4.contour(
        0.5 * (xe[:-1] + xe[1:]), 0.5 * (ye[:-1] + ye[1:]), H.T,
        levels=5, colors="blue", linewidths=0.8, alpha=0.7,
    )
    ax4.set_title("Generated Density (heat) + Real Contours (blue)")
    ax4.set_aspect("equal")
    ax4.set_xlabel("x")
    ax4.set_ylabel("y")

    fig.suptitle(f"Drifting Model — {dataset_name}", fontsize=14, fontweight="bold")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def create_animation_frames(frames_dir: str):
    """Combine saved frames into a GIF if possible."""
    try:
        from PIL import Image
        frames = sorted(Path(frames_dir).glob("frame_*.png"))
        if not frames:
            return
        images = [Image.open(f) for f in frames]
        gif_path = os.path.join(os.path.dirname(frames_dir), "training_animation.gif")
        images[0].save(
            gif_path, save_all=True, append_images=images[1:],
            duration=200, loop=0,
        )
        print(f"Saved animation: {gif_path}")
    except ImportError:
        print("Install Pillow to create GIF animation: pip install Pillow")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # --- Prepare output directories ---
    out_dir = Path(args.output_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # --- Create synthetic dataset ---
    dataset_fn = DATASETS[args.dataset]
    real_data_all = dataset_fn(args.n_data).to(device)
    # Normalize to roughly [-1, 1]
    data_std = real_data_all.std()
    data_mean = real_data_all.mean(dim=0)
    real_data_all = (real_data_all - data_mean) / (data_std + 1e-8)

    print(f"Dataset: {args.dataset}, samples: {len(real_data_all)}, range: "
          f"[{real_data_all.min().item():.2f}, {real_data_all.max().item():.2f}]")

    # --- Build generator ---
    gen = Generator(
        noise_dim=args.noise_dim,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
    ).to(device)
    n_params = sum(p.numel() for p in gen.parameters())
    print(f"Generator parameters: {n_params:,}")

    # --- Optional EMA target network ---
    gen_ema = None
    if args.use_ema:
        gen_ema = copy.deepcopy(gen).requires_grad_(False)
        print(f"Using EMA target (decay={args.ema_decay})")

    # --- Optional learnable feature map phi ---
    phi = None
    phi_optimizer = None
    phi_scheduler = None
    if args.use_phi:
        phi = PhiNet(
            phi_dim=args.phi_dim,
            hidden_dim=args.phi_hidden_dim,
            n_layers=args.phi_n_layers,
            normalize=not args.no_phi_norm,
        ).to(device)
        phi_n_params = sum(p.numel() for p in phi.parameters())
        print(f"PhiNet parameters: {phi_n_params:,} (dim={args.phi_dim})")
        phi_lr = args.phi_lr if args.phi_lr is not None else args.lr
        phi_optimizer = optim.Adam(phi.parameters(), lr=phi_lr)
        phi_scheduler = optim.lr_scheduler.CosineAnnealingLR(phi_optimizer, T_max=args.steps)

    unit_dir = not args.no_unit_dir
    norm_dist = args.norm_dist
    if args.method == "alg2":
        drift_fn = compute_drifting_field
    elif args.method == "sinkhorn":
        drift_fn = sinkhorn_drifting
    else:
        drift_fn = entropy_regularized_drifting
    drift_kwargs = dict(tau=args.tau, unit_direction=unit_dir, norm_dist=norm_dist,
                         squared_dist=args.squared_dist,
                         sinkhorn_iters=args.sinkhorn_iters)
    print(f"Method: {args.method}")
    if args.squared_dist:
        print("Using squared distance kernel")
    if unit_dir:
        print("Using unit-direction normalization in V")
    if norm_dist:
        print("Using distance normalization (Eq. 21)")
    if args.use_phi:
        print(f"Phi loss: {args.phi_loss}")

    optimizer = optim.Adam(gen.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps)

    # --- Training ---
    losses = []
    frame_idx = 0
    vis_interval = max(1, args.steps // args.n_vis_frames)

    for step in range(1, args.steps + 1):
        gen.train()

        # Sample noise and generate
        eps = torch.randn(args.batch_size, args.noise_dim, device=device)
        x = gen(eps)  # [B, 2]

        # Sample real data (positive samples)
        idx = torch.randint(0, len(real_data_all), (args.n_pos,))
        y_pos = real_data_all[idx]

        # Determine negative samples
        if gen_ema is not None:
            with torch.no_grad():
                x_ema = gen_ema(eps)
            y_neg = x_ema
        else:
            y_neg = x.detach()

        # --- Phi path: lift everything into phi-space ---
        phi_loss_val = None
        if phi is not None:
            phi.train()
            # Step 1: Train phi (multiple updates)
            for _ in range(args.phi_iters):
                if args.phi_loss == "v_norm":
                    # Original: maximize ||V_φ||²
                    phi_x_v = phi(x.detach())
                    phi_yp_v = phi(y_pos)
                    phi_yn_v = phi(y_neg.detach())
                    V_phi = drift_fn(phi_x_v, phi_yp_v, phi_yn_v, **drift_kwargs)
                    phi_loss = -(V_phi ** 2).mean()
                elif args.phi_loss == "dv":
                    # Direction 3: DV log-partition
                    phi_loss = compute_phi_loss_dv(
                        phi, x.detach(), y_pos, y_neg.detach(), args.tau)
                elif args.phi_loss == "contrastive":
                    # Direction 5: joint softmax contrastive
                    phi_loss = compute_phi_loss_contrastive(
                        phi, x.detach(), y_pos, y_neg.detach(), args.tau)
                elif args.phi_loss == "pos_witness":
                    # Maximize witness at data points
                    phi_loss = compute_phi_loss_pos_witness(
                        phi, x.detach(), y_pos, y_neg.detach(), args.tau)
                elif args.phi_loss == "witness":
                    # Maximize Φ(data) - Φ(gen)
                    phi_loss = compute_phi_loss_witness(
                        phi, x.detach(), y_pos, y_neg.detach(), args.tau)

                phi_optimizer.zero_grad()
                phi_loss.backward()
                torch.nn.utils.clip_grad_norm_(phi.parameters(), max_norm=1.0)
                phi_optimizer.step()
            phi_scheduler.step()
            phi_loss_val = phi_loss.item()

            # Step 2: Compute drifting field entirely in phi-space (no grad, updated phi)
            with torch.no_grad():
                phi_x_d = phi(x.detach())
                phi_yp_d = phi(y_pos)
                phi_yn_d = phi(y_neg)
                V = drift_fn(phi_x_d, phi_yp_d, phi_yn_d, **drift_kwargs)
                target = (phi_x_d + V).detach()

            # Step 3: Generator loss in phi-space — gradient flows through phi(x) to f_θ
            loss = ((phi(x) - target) ** 2).mean()
        else:
            # Standard path (no phi)
            with torch.no_grad():
                V = drift_fn(x.detach(), y_pos, y_neg, **drift_kwargs)
            target = (x + V).detach()
            loss = ((x - target) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if gen_ema is not None:
            update_ema(gen_ema, gen, args.ema_decay)

        losses.append(loss.item())

        # --- Logging ---
        if step % args.log_interval == 0 or step == 1:
            mean_v_norm = V.norm(dim=-1).mean().item()
            log_str = (f"[Step {step:>6d}/{args.steps}]  loss={loss.item():.6f}  "
                       f"mean|V|={mean_v_norm:.6f}  lr={scheduler.get_last_lr()[0]:.2e}")
            if phi_loss_val is not None:
                log_str += f"  phi_loss={phi_loss_val:.6f}"
            print(log_str)

        # --- Visualization ---
        if step % vis_interval == 0 or step == 1 or step == args.steps:
            gen.eval()
            vis_gen = gen_ema if gen_ema is not None else gen
            with torch.no_grad():
                vis_eps = torch.randn(args.n_vis_samples, args.noise_dim, device=device)
                vis_x = vis_gen(vis_eps)

                # Compute V for visualization
                vis_idx = torch.randint(0, len(real_data_all), (args.n_pos,))
                vis_y_pos = real_data_all[vis_idx]
                vis_V = None
                vis_phi_gen = None
                vis_phi_real = None
                if phi is not None:
                    vis_phi_gen = phi(vis_x).cpu().numpy()
                    vis_phi_real = phi(vis_y_pos).cpu().numpy()
                else:
                    vis_V = drift_fn(vis_x, vis_y_pos, vis_x, **drift_kwargs)

            plot_training_state(
                real_data=real_data_all.cpu().numpy(),
                gen_samples=vis_x.cpu().numpy(),
                V_field=vis_V.cpu().numpy() if vis_V is not None else None,
                losses=losses,
                step=step,
                total_steps=args.steps,
                dataset_name=args.dataset,
                save_path=str(frames_dir / f"frame_{frame_idx:04d}.png"),
                phi_gen_samples=vis_phi_gen,
                phi_real_data=vis_phi_real,
            )
            frame_idx += 1

    # --- Save final plot ---
    gen.eval()
    final_gen = gen_ema if gen_ema is not None else gen
    with torch.no_grad():
        final_eps = torch.randn(args.n_vis_samples, args.noise_dim, device=device)
        final_x = final_gen(final_eps)
        final_idx = torch.randint(0, len(real_data_all), (args.n_pos,))
        final_V = None
        final_phi_gen = None
        final_phi_real = None
        if phi is not None:
            final_phi_gen = phi(final_x).cpu().numpy()
            final_phi_real = phi(real_data_all[final_idx]).cpu().numpy()
        else:
            final_V = drift_fn(final_x, real_data_all[final_idx], final_x, **drift_kwargs)

    plot_training_state(
        real_data=real_data_all.cpu().numpy(),
        gen_samples=final_x.cpu().numpy(),
        V_field=final_V.cpu().numpy() if final_V is not None else None,
        losses=losses,
        step=args.steps,
        total_steps=args.steps,
        dataset_name=args.dataset,
        save_path=str(out_dir / "final_result.png"),
        phi_gen_samples=final_phi_gen,
        phi_real_data=final_phi_real,
    )
    print(f"Saved final result: {out_dir / 'final_result.png'}")

    # --- Create GIF ---
    create_animation_frames(str(frames_dir))

    # --- Save model ---
    ckpt_path = out_dir / "generator.pt"
    ckpt = {
        "state_dict": gen.state_dict(),
        "args": vars(args),
        "data_mean": data_mean.cpu(),
        "data_std": data_std.cpu(),
    }
    if gen_ema is not None:
        ckpt["ema_state_dict"] = gen_ema.state_dict()
    if phi is not None:
        ckpt["phi_state_dict"] = phi.state_dict()
    torch.save(ckpt, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}")

    # --- Final loss plot ---
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(losses, linewidth=0.6, alpha=0.3, label="raw")
    # Smoothed
    window = min(100, len(losses) // 10)
    if window > 1:
        smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(losses)), smoothed, linewidth=1.5, label=f"smoothed (w={window})")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(str(out_dir / "loss_curve.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved loss curve: {out_dir / 'loss_curve.png'}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Drifting Model — 2D Synthetic Training")
    parser.add_argument("--dataset", type=str, default="gaussian_mixture",
                        choices=list(DATASETS.keys()),
                        help="Synthetic dataset to train on")
    parser.add_argument("--n_data", type=int, default=10000,
                        help="Number of data samples to generate")
    parser.add_argument("--gpu", type=int, default=None,
                        help="GPU device index to use (e.g. 4)")
    parser.add_argument("--noise_dim", type=int, default=16,
                        help="Dimension of input noise")
    parser.add_argument("--hidden_dim", type=int, default=256,
                        help="Hidden dimension of generator MLP")
    parser.add_argument("--n_layers", type=int, default=4,
                        help="Number of hidden layers in generator")
    parser.add_argument("--batch_size", type=int, default=512,
                        help="Batch size (number of generated samples per step)")
    parser.add_argument("--n_pos", type=int, default=512,
                        help="Number of positive (real data) samples per step")
    parser.add_argument("--tau", type=float, default=0.1,
                        help="Temperature for kernel softmax")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--steps", type=int, default=5000,
                        help="Number of training steps")
    parser.add_argument("--log_interval", type=int, default=100,
                        help="Print loss every N steps")
    parser.add_argument("--n_vis_frames", type=int, default=50,
                        help="Number of visualization frames to save")
    parser.add_argument("--n_vis_samples", type=int, default=3000,
                        help="Number of samples for visualization")
    parser.add_argument("--no_unit_dir", action="store_true",
                        help="Disable unit-direction normalization in V")
    parser.add_argument("--norm_dist", action="store_true",
                        help="Normalize distances by mean (Eq. 21: adaptive temperature)")
    parser.add_argument("--squared_dist", action="store_true",
                        help="Use squared distance kernel (entropy method only)")
    parser.add_argument("--method", type=str, default="alg2",
                        choices=["alg2", "entropy", "sinkhorn"],
                        help="Drifting field method: alg2 (Algorithm 2), entropy (simplified), or sinkhorn (Section 6 OT coupling)")
    parser.add_argument("--sinkhorn_iters", type=int, default=20,
                        help="Number of Sinkhorn iterations (sinkhorn method only)")
    parser.add_argument("--use_ema", action="store_true",
                        help="Use EMA target network for stable targets")
    parser.add_argument("--ema_decay", type=float, default=0.999,
                        help="EMA decay rate (default: 0.999)")
    parser.add_argument("--use_phi", action="store_true",
                        help="Enable learnable feature map phi for distance computation")
    parser.add_argument("--phi_dim", type=int, default=32,
                        help="Feature space dimension for phi")
    parser.add_argument("--phi_hidden_dim", type=int, default=256,
                        help="Hidden dimension of phi MLP")
    parser.add_argument("--phi_n_layers", type=int, default=3,
                        help="Number of hidden layers in phi MLP")
    parser.add_argument("--phi_lr", type=float, default=None,
                        help="Learning rate for phi optimizer (default: same as --lr)")
    parser.add_argument("--phi_iters", type=int, default=1,
                        help="Number of phi update steps per generator step")
    parser.add_argument("--no_phi_norm", action="store_true",
                        help="Disable spherical normalization of phi outputs")
    parser.add_argument("--phi_loss", type=str, default="v_norm",
                        choices=["v_norm", "dv", "contrastive", "pos_witness", "witness"],
                        help="Phi training loss: v_norm (||V||²), "
                             "dv (Donsker-Varadhan), "
                             "contrastive (InfoNCE), "
                             "pos_witness (maximize Φ at data), "
                             "witness (maximize Φ(data) - Φ(gen))")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Output directory")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
