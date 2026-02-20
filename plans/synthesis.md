# Synthesis: Deriving Feature Regularization from Entropy Regularization

## The Problem

When extending the drifting field to use a learned feature map $\phi: \mathbb{R}^D \to \mathbb{R}^F$, the optimization over $\phi$ is unbounded:

- $\max_\phi \Phi_\phi(x) = \tau \log N$ (Prop 4) — trivial collapse exploit
- $\max_\phi \|V_\phi\|^2$ — unbounded via scaling $\phi \to \alpha\phi$

**Current fix**: L2-normalize $\phi$ outputs (heuristic).

**Goal**: Find a formulation where entropy regularization alone simultaneously yields softmax weights (sample selection) AND bounded $\phi$-optimization (feature regularization).

---

## Summary of All 5 Directions

| Direction | $\max_\phi$ bounded? | Equilibrium = 0? | One principle? | Practical? |
|-----------|---------------------|-------------------|----------------|------------|
| **1. Full MMD²** | Yes ($\le 2$), but exploit hits $\approx 2$ | Yes | Yes | Same cost |
| **2. Sinkhorn** | **No** | N/A | Yes | Good field properties |
| **3. DV/KL log-partition** | **Yes** ($\tau \log M$) | Yes | ~Yes (same LSE twice) | Same cost + $O(M)$ |
| **4. f-divergence** | Confirms Dir 3 | Depends on $f$ | KL = unique one-principle | Theoretical |
| **5. Contrastive** | **Yes** ($-\log N$) | No ($-\log 2$) | Yes (single partition) | Simplest |

---

## Direction-by-Direction Assessment

### Direction 1: Full MMD² (all three terms)

**Idea**: Use $\operatorname{MMD}^2_\tau(p,q;\phi) = \mathbb{E}_{pp}[k_\phi] - 2\mathbb{E}_{pq}[k_\phi] + \mathbb{E}_{qq}[k_\phi]$ with $k_\phi(x,y) = \exp(-\|\phi(x)-\phi(y)\|/\tau) \in [0,1]$.

**Result**: **Partial success**. The objective is bounded in $[0, 2]$ because $k \in [0,1]$. But the Prop 4 exploit *still nearly achieves the bound* ($\approx 2 - 4/N$). The self-terms $\mathbb{E}_{pp}[k]$ and $\mathbb{E}_{qq}[k]$ have the **wrong sign** — they *reward* within-class collapse (mapping all data to one point gives $k_{pp} = 1$), which is exactly what the exploit does.

**Key insight**: Boundedness is achieved but the optimum is still degenerate. The self-terms, which were hoped to act as regularizers, actually incentivize the exploit.

**Verdict**: Bounded but useless — the maximizer is a trivial binary classifier.

---

### Direction 2: Sinkhorn Joint Coupling

**Idea**: Replace two independent softmax weight vectors with a single joint coupling matrix $\gamma \in \Pi(\mu, \nu)$, solved by Sinkhorn iterations.

**Result**: **Fails**. The exploit maps all data to one point and all generated samples to another at distance $t$, giving a constant cost matrix $C_{kj} = t$. The marginal constraints are trivially satisfied by the product coupling $\gamma = \mu \otimes \nu$, and the transport cost is simply $t \to \infty$.

**Key insight**: Marginal constraints control mass *allocation* (combinatorial structure) but cannot control cost *scale* (geometric structure). Boundedness requires geometric constraints on $\phi$, not combinatorial constraints on the coupling.

**Verdict**: The Sinkhorn coupling provides excellent practical properties (load balancing, implicit repulsion, global coordination) but does NOT solve $\phi$-boundedness. Best used as **normalized $\phi$ + Sinkhorn coupling**.

---

### Direction 3: Donsker-Varadhan / KL Log-Partition ★ WINNER

**Idea**: Wrap the witness $\Phi_\phi$ in the Donsker-Varadhan variational formula:

$$\mathcal{L}_\phi = \frac{1}{N}\sum_j \Phi_\phi(y_j) - \tau \log\left(\frac{1}{M}\sum_k \exp(\Phi_\phi(z_k)/\tau)\right)$$

The log-partition function $\tau \log \mathbb{E}_q[\exp(\Phi_\phi/\tau)]$ acts as a natural normalizer.

**Result**: **Succeeds**. Under the Prop 4 exploit:
- $\Phi_\phi(y_j) \to \tau \log M$ (finite, as before)
- But $\exp(\Phi_\phi(z_1)/\tau) = M$ while all other $\exp(\Phi_\phi(z_k)/\tau) \to 0$
- The log-partition term: $\tau \log(M/M) = 0$
- **Total**: $\mathcal{L}_\phi \to \tau \log M$ (finite!)

The DV upper bound guarantees $\mathcal{L}_\phi \le \tau D_{\mathrm{KL}}(p \| q)$ for any $\phi$.

**Two layers of entropy (same LSE structure)**:
1. **Inner**: $\operatorname{LSE}_\tau(\{s_\phi(x,y_j)\}) = \max_{w \in \Delta} [\sum w_j s_j + \tau H(w)]$ → softmax weights (sample selection)
2. **Outer**: $\tau \log \mathbb{E}_q[\exp(\Phi/\tau)] = \max_{u \in \Delta} [\sum u_k \Phi_k + \tau H(u)]$ → importance weights (feature regularization)

**Properties verified**:
- ✅ Bounded: $\sup_\phi \mathcal{L}_\phi \le \tau \log M$
- ✅ Equilibrium: $\mathcal{L}_\phi = 0$ when $q = p$
- ✅ Collapse immunity: $\phi = \text{const} \Rightarrow \mathcal{L}_\phi = 0$ (minimum when $q \ne p$)
- ✅ Scaling: $\phi \to \alpha\phi$ changes effective temperature; DV bound still holds
- ✅ Drifting field: importance-weighted $V^{\mathrm{DV}}(z_k) = u_k \cdot V(z_k)$ where $u_k = \operatorname{softmax}(\Phi(z_k)/\tau)$

**Verdict**: The most principled solution. Same computational cost. The "one principle" question is debatable — it's "one mathematical tool (LSE/log-partition) applied twice in natural composition."

---

### Direction 4: f-Divergence via Convex Conjugate

**Idea**: Use the variational representation $D_f(p\|q) = \sup_T \{\mathbb{E}_p[T] - \mathbb{E}_q[f^*(T)]\}$ with $T = \Phi_\phi/\tau$.

**Result**: **Confirms Direction 3**. The key theorem: **KL is the unique f-divergence where both the inner entropy (softmax) and outer penalty ($f^*$) use the same convex conjugate** (the exponential, which is the conjugate of negative entropy). This makes KL/DV the canonical "one principle" choice.

Other f-divergences analyzed:
- **Jensen-Shannon**: $f^*(u) = -\log(2 - \exp(u))$ gives a hard barrier at $\log 2$. Completely prevents the exploit but may be too restrictive. Arguably "two principles" (inner entropy ≠ JS conjugate).
- **Reverse KL**: Domain incompatibility ($T < 0$ required but $\Phi_\phi > 0$ at data points).
- **$\chi^2$**: Quadratic penalty, moderate regularization, doesn't fully prevent divergence.

**Verdict**: Theoretical confirmation that Direction 3 (DV/KL) is the unique canonical answer to "one principle."

---

### Direction 5: Contrastive Log-Ratio with Joint Partition

**Idea**: Put ALL candidates (both $\{y_j\}$ and $\{z_k\}$) in a SINGLE softmax partition:

$$L_\phi(x) = \frac{1}{N}\sum_j \log \frac{\exp(s_\phi(x, y_j)/\tau)}{\sum_{j'}\exp(s_\phi(x,y_{j'})/\tau) + \sum_k \exp(s_\phi(x,z_k)/\tau)}$$

**Result**: **Succeeds for boundedness**. Since each term is a log-probability:

$$\sup_\phi L_\phi \le -\log N$$

proven via Jensen's inequality. The single partition function is inherently self-normalizing.

**Properties**:
- ✅ Bounded: $L_\phi \in [-\log(N+M), 0]$, tight bound $-\log N$
- ❌ Equilibrium: $L_\phi \to -\log 2$ when $q = p$ (not zero!) — analogous to Bayes error
- ✅ Collapse immunity: $\phi = \text{const}$ gives $L_\phi = \log(N/(N+M))$ (suboptimal)
- ✅ Scaling: self-regularizing ($\alpha \to \infty$ sends $L_\phi \to -\infty$, so optimizer avoids it)
- ⚠️ Drifting field: different structure (single partition mixes attraction/repulsion weights)

**Verdict**: Simplest bounded formulation. The nonzero equilibrium is the main weakness, but the gradient still vanishes at $q = p$. Most natural for practitioners familiar with contrastive learning (InfoNCE).

---

## Head-to-Head: Direction 3 (DV) vs Direction 5 (Contrastive)

| Property | Dir 3 (DV/KL) | Dir 5 (Contrastive) |
|----------|---------------|---------------------|
| Bound | $\tau \log M$ | $-\log N$ (tighter) |
| Equilibrium value | 0 ✅ | $-\log 2$ ❌ |
| Gradient at equilibrium | 0 ✅ | 0 ✅ |
| Drifting field structure | Standard + importance weights | Modified (single partition) |
| "One principle" | Two LSEs composed | Single LSE over joint set |
| Implementation complexity | Moderate (two-pass witness + log-partition) | Simple (one softmax over $N+M$) |
| Connection to literature | Donsker-Varadhan, f-GAN | InfoNCE, contrastive learning |

**Recommendation**:
- **Direction 3 (DV)** is better theoretically (clean equilibrium, standard field structure, canonical "one principle" per Direction 4).
- **Direction 5 (Contrastive)** is simpler to implement and may be better practically (single partition is cheaper, tighter bound).
- **Both are worth implementing and testing empirically.**

---

## Proposed Next Steps

### 1. Implement Direction 3 (DV-regularized $\phi$ loss)

Replace the current `phi_loss = -(V_phi ** 2).mean()` with:

```python
# Compute witness at data points
Phi_data = compute_witness(phi, y_pos, y_neg, tau)  # [N]
# Compute witness at generated points
Phi_gen = compute_witness(phi, z, y_neg, tau)  # [M]
# DV objective
term1 = Phi_data.mean()
term2 = tau * (torch.logsumexp(Phi_gen / tau, dim=0) - math.log(M))
L_phi = term1 - term2
phi_loss = -L_phi  # maximize
```

### 2. Implement Direction 5 (Contrastive $\phi$ loss)

```python
# Joint partition over all candidates
all_candidates = torch.cat([y_pos, z], dim=0)  # [N+M, D]
phi_all = phi(all_candidates)  # [N+M, F]
phi_x = phi(x)  # [B, F]
sim = -torch.cdist(phi_x, phi_all) / tau  # [B, N+M]
# Log-probability of data candidates
log_probs = sim[:, :N] - torch.logsumexp(sim, dim=1, keepdim=True)  # [B, N]
L_phi = log_probs.mean()
phi_loss = -L_phi  # maximize
```

### 3. Empirical comparison

Run all three variants on the 2D datasets:
- Baseline: `--use_phi --no_phi_norm` (unbounded, expect divergence)
- Current: `--use_phi` (L2-normalized $\phi$)
- Direction 3: DV-regularized loss (no normalization needed)
- Direction 5: Contrastive loss (no normalization needed)
- Hybrid: DV or contrastive + L2-normalization (belt and suspenders)

### 4. Key metrics to compare
- Training stability (does $\phi$ diverge?)
- Final sample quality (visual + histogram overlap)
- $\|\phi\|$ trajectory (does it stay bounded without normalization?)
- $\|V\|$ magnitude (does the drifting signal remain useful?)

---

## Files in `plans/`

| File | Direction | Status |
|------|-----------|--------|
| `direction1_full_mmd.md` | Full MMD² | Partial success (bounded but degenerate) |
| `direction2_sinkhorn.md` | Sinkhorn coupling | Fails (unbounded) |
| `direction3_kl_logpartition.md` | DV/KL log-partition | **Winner** (bounded, clean equilibrium) |
| `direction4_f_divergence.md` | f-divergence conjugate | Confirms Dir 3 as canonical |
| `direction5_contrastive.md` | Contrastive log-ratio | **Runner-up** (bounded, simpler, nonzero equilibrium) |
| `synthesis.md` | This file | Comparison and next steps |
