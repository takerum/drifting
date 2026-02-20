# Direction 2: Entropy Regularization on the Joint Cost Matrix (Sinkhorn Coupling)

## Motivation and Setup

In the drifting models framework, the generator $f_\theta$ maps noise $\epsilon$ to samples
$x = f_\theta(\epsilon) \sim q_\theta$. The drifting field is:

$$V(x) = \sum_j w^+_j (y_j - x) - \sum_k w^-_k (z_k - x)$$

where the softmax weights are:

$$w^+_j = \operatorname{softmax}_{\tau}(-\|x - y_j\|), \quad w^-_k = \operatorname{softmax}_{\tau}(-\|x - z_k\|)$$

The existing note (Direction 1) established that the potential:

$$\Phi(x) = \operatorname{LSE}_\tau(\{s(x,y_j)\}) - \operatorname{LSE}_\tau(\{s(x,z_k)\})$$

is an entropy-regularized witness of the Energy Distance. The key variational identity is:

$$\operatorname{LSE}_\tau(\{a_i\}) = \max_{w \in \Delta} \left[ \sum_i w_i a_i + \tau H(w) \right]$$

where $H(w) = -\sum_i w_i \log w_i$ is the Shannon entropy, and the maximizer is the softmax.

**The problem with learned features $\phi$:** When we replace $s(x,y) = -\|x-y\|$ with
$s_\phi(x,y) = -\|\phi(x) - \phi(y)\|$, the optimization $\max_\phi \Phi_\phi(x)$ is **unbounded**:

- $\sup_\phi \Phi_\phi = \tau \log N$ (trivial collapse: map all $y_j$ to one point, $z_k$ to another)
- $\max_\phi \|V_\phi\|^2$ is unbounded ($\phi$ can scale arbitrarily)

The current fix -- L2-normalizing $\phi$ outputs -- is a heuristic without theoretical grounding.

**This note investigates:** Can we entropy-regularize a single JOINT weight matrix
$W \in \mathbb{R}^{M \times N}$ (instead of two independent weight vectors) and obtain:
1. Generalized softmax weights (for sample selection)
2. Bounded optimization over $\phi$ (no normalization needed)

---

## 1. The Joint Entropy-Regularized Objective

### 1.1. Entropy-Regularized Optimal Transport

Let $\{y_j\}_{j=1}^N \sim p_{\mathrm{data}}$ be data samples and $\{z_k\}_{k=1}^M \sim q_\theta$ be generated samples.
Define the cost matrix:

$$C_{kj} = c_\phi(z_k, y_j) = \|\phi(z_k) - \phi(y_j)\|$$

with uniform marginals $\mu = (1/M, \ldots, 1/M) \in \mathbb{R}^M$ and $\nu = (1/N, \ldots, 1/N) \in \mathbb{R}^N$.

The entropy-regularized optimal transport (Sinkhorn) problem is:

$$W_\tau(q, p; \phi) := \min_{\gamma \in \Pi(\mu, \nu)} \left[ \sum_{k,j} \gamma_{kj} \, c_\phi(z_k, y_j) - \tau H(\gamma) \right]$$

where:
- $\Pi(\mu, \nu) = \{ \gamma \geq 0 : \gamma \mathbf{1}_N = \mu, \gamma^\top \mathbf{1}_M = \nu \}$ is the set of couplings
- $H(\gamma) = -\sum_{k,j} \gamma_{kj} \log \gamma_{kj}$ is the entropy of the coupling matrix
- $\tau > 0$ is the regularization strength

The **$\phi$-objective** is:

$$\max_\phi W_\tau(q, p; \phi)$$

The idea: maximize the transport cost to find the feature space $\phi$ where the two distributions
are most separated (analogous to the critic/discriminator in adversarial approaches).

### 1.2. Comparison with the Decoupled Formulation

In the existing (decoupled) formulation, for each $x$ we independently compute:

$$\Phi(x) = \max_{w^+ \in \Delta_N} \left[\sum_j w^+_j s_\phi(x, y_j) + \tau H(w^+)\right] - \max_{w^- \in \Delta_M} \left[\sum_k w^-_k s_\phi(x, z_k) + \tau H(w^-)\right]$$

This entropy-regularizes two SEPARATE weight vectors. The coupling between data and generated
samples is only through $x$.

In the Sinkhorn formulation, we entropy-regularize a SINGLE matrix $\gamma \in \mathbb{R}^{M \times N}$,
with marginal constraints coupling ALL generated samples to ALL data samples simultaneously.

---

## 2. The Sinkhorn Solution and Generalized Softmax

### 2.1. Optimal Coupling

The Lagrangian for the entropy-regularized OT problem is:

$$\mathcal{L}(\gamma, f, g) = \sum_{k,j} \gamma_{kj} c_{kj} + \tau \sum_{k,j} \gamma_{kj} \log \gamma_{kj} - \sum_k f_k \left(\sum_j \gamma_{kj} - \mu_k\right) - \sum_j g_j \left(\sum_k \gamma_{kj} - \nu_j\right)$$

Setting $\partial \mathcal{L} / \partial \gamma_{kj} = 0$:

$$c_{kj} + \tau (\log \gamma_{kj} + 1) - f_k - g_j = 0$$

$$\gamma^*_{kj} = \exp\left((f_k + g_j - c_{kj})/\tau - 1\right)$$

Defining $u_k = \exp(f_k/\tau - 1/2)$ and $v_j = \exp(g_j/\tau - 1/2)$ and the Gibbs kernel:

$$K_{kj} = \exp(-c_{kj}/\tau)$$

the optimal coupling takes the factored form:

$$\boxed{\gamma^*_{kj} = u_k \, K_{kj} \, v_j}$$

where $u \in \mathbb{R}^M_{>0}$ and $v \in \mathbb{R}^N_{>0}$ are the Sinkhorn scaling factors, determined by the
marginal constraints:

$$\sum_j \gamma^*_{kj} = \mu_k \;\Rightarrow\; u_k \sum_j K_{kj} v_j = 1/M \quad \text{(row constraint)}$$

$$\sum_k \gamma^*_{kj} = \nu_j \;\Rightarrow\; v_j \sum_k u_k K_{kj} = 1/N \quad \text{(column constraint)}$$

### 2.2. Sinkhorn Iterations (Log-Domain)

In log-domain, define $\alpha_k = \log u_k$, $\beta_j = \log v_j$. The iterations are:

$$\alpha_k^{(t+1)} = \log(1/M) - \operatorname{LSE}_j(\beta_j^{(t)} - c_{kj}/\tau)$$

$$\beta_j^{(t+1)} = \log(1/N) - \operatorname{LSE}_k(\alpha_k^{(t+1)} - c_{kj}/\tau)$$

where $\operatorname{LSE}_j(a_j) = \log(\sum_j \exp(a_j))$. These converge to the unique optimal dual variables.

### 2.3. Row-Conditional Weights (Generalized Softmax)

The row-conditional weights (probability that $z_k$ is matched to $y_j$) are:

$$\gamma^*_{kj} / \left(\sum_{j'} \gamma^*_{kj'}\right) = \frac{u_k K_{kj} v_j}{u_k \sum_{j'} K_{kj'} v_{j'}} = \frac{K_{kj} v_j}{\sum_{j'} K_{kj'} v_{j'}} = \frac{\exp(-c_{kj}/\tau + \beta_j)}{\sum_{j'} \exp(-c_{kj'}/\tau + \beta_{j'})}$$

This is a **softmax with Sinkhorn corrections**: the logits $-c_{kj}/\tau$ are shifted by
the column dual variables $\beta_j = \log v_j$. These corrections encode global information
about the column marginals.

**Reduction to standard softmax:** When $N = M$ and the Sinkhorn iterations are initialized
at $\beta_j = 0$ and we run zero iterations, the row-conditional weights reduce to:

$$\exp(-c_{kj}/\tau) / \sum_{j'} \exp(-c_{kj'}/\tau) = \operatorname{softmax}_{\tau}(-c_{k,:})$$

which is exactly the standard softmax used in the decoupled formulation. The Sinkhorn
corrections ($\beta_j \neq 0$) encode the constraint that each data point $y_j$ must receive
exactly $1/N$ of the total mass -- preventing multiple generated samples from "piling up"
on a single data point.

---

## 3. Boundedness Analysis of $\max_\phi W_\tau$

This is the critical question: **Is $\max_\phi W_\tau(q, p; \phi)$ bounded?**

### 3.1. Upper Bound Attempt via Entropy

The Sinkhorn distance satisfies:

$$W_\tau(q, p; \phi) \leq W_1(\phi_\# q, \phi_\# p)$$

where $W_1$ is the (unregularized) 1-Wasserstein distance. This is because the entropy
term $-\tau H(\gamma)$ is non-positive ($H(\gamma) \geq 0$ for probability measures), so:

$$W_\tau = \min_{\gamma} \left[\langle C, \gamma \rangle - \tau H(\gamma)\right] \leq \min_{\gamma} \langle C, \gamma \rangle = W_1$$

But this upper bound is $W_1$ in the $\phi$-feature space, which is itself unbounded over $\phi$.

### 3.2. The Collapse Exploit (Proposition 4 Analog)

**Claim:** $\max_\phi W_\tau(q, p; \phi) = +\infty$. The joint coupling does NOT provide boundedness.

**Proof:** Consider the following choice of $\phi$:

$$\phi(y_j) = 0 \in \mathbb{R}^d \text{ for all } j = 1, \ldots, N \quad \text{(all data mapped to origin)}$$

$$\phi(z_k) = t \cdot e_1 \in \mathbb{R}^d \text{ for all } k = 1, \ldots, M \quad \text{(all generated mapped to } (t, 0, \ldots, 0)\text{)}$$

Then the cost matrix is constant:

$$c_\phi(z_k, y_j) = \|t \cdot e_1 - 0\| = t \quad \text{for all } k, j$$

The Gibbs kernel is also constant:

$$K_{kj} = \exp(-t/\tau) \quad \text{for all } k, j$$

**Key observation:** When the cost matrix is constant, ANY coupling $\gamma \in \Pi(\mu, \nu)$
achieves the same transport cost:

$$\sum_{k,j} \gamma_{kj} \cdot t = t \cdot \sum_{k,j} \gamma_{kj} = t \cdot 1 = t$$

(since $\gamma$ is a coupling, its entries sum to 1 when $\mu$ and $\nu$ are probability measures).

The entropy term: for constant $K$, the Sinkhorn solution is $\gamma^*_{kj} = \mu_k \cdot \nu_j = 1/(MN)$,
which is the product (independent) coupling. Its entropy is:

$$H(\gamma^*) = -\sum_{k,j} \frac{1}{MN} \log \frac{1}{MN} = \log(MN)$$

Therefore:

$$W_\tau(q, p; \phi) = t - \tau \cdot \log(MN)$$

As $t \to \infty$, **$W_\tau \to \infty$**.

**Conclusion:** The entropy regularization on the joint coupling does NOT bound
$\max_\phi W_\tau(q, p; \phi)$. The marginal constraints are trivially satisfied when
the cost matrix is constant.

### 3.3. Why the Marginal Constraints Do Not Help

The intuition for why joint coupling might help was: "the coupling between rows means no
single $\phi$-manipulation can degenerate the objective." Let us see precisely why this fails.

In the **decoupled** formulation, the exploit works as follows:
- Set $\phi$ so that $s_\phi(x, y_j) = -\epsilon$ (near zero) and $s_\phi(x, z_k) = -T$ (very negative)
- Then $\operatorname{LSE}_\tau(\{-\epsilon, \ldots, -\epsilon\}) = -\epsilon + \tau \log N \approx \tau \log N$
- And $\operatorname{LSE}_\tau(\{-T, \ldots, -T\}) = -T + \tau \log M \approx 0$ (for large $T$ with appropriate scaling)
- Net: $\Phi_\phi \approx \tau \log N \to \sup = \tau \log N$

In the **joint coupling** formulation, the exploit is even simpler:
- Map all $y_j$ to one point, all $z_k$ to another point at distance $t$
- ALL entries of the cost matrix equal $t$
- The marginal constraints say: $\sum_j \gamma_{kj} = 1/M$ and $\sum_k \gamma_{kj} = 1/N$
- These are constraints on the marginal SUMS, not on individual entries
- When all costs are identical, the constraints are trivially satisfiable (by $\gamma = \mu \times \nu$)
- The optimal transport cost is simply $t$ (independent of the coupling!)

**The fundamental issue:** Marginal constraints restrict HOW mass is distributed, but they
cannot restrict the SCALE of the cost. When $\phi$ can make all pairwise costs uniformly large,
the constraints have nothing to bite on.

### 3.4. What About Non-Constant Cost Matrices?

One might hope that for "generic" $\phi$ (where costs are not all equal), the marginal constraints
provide some implicit regularization. Let us check.

Consider $\phi$ such that:

$$\phi(z_k) = t \cdot e_k \quad \text{(each generated sample mapped to a different axis direction, scaled by } t\text{)}$$

$$\phi(y_j) = 0 \quad \text{(all data at origin)}$$

Then $c_{kj} = \|t \cdot e_k\| = t$ for all $k, j$. We are back to the constant case.

Alternatively:

$$\phi(z_k) = t \cdot e_1 + \delta_k \quad \text{(all generated near } (t, 0, \ldots) \text{ with small perturbation)}$$

$$\phi(y_j) = \epsilon_j \quad \text{(all data near origin with small perturbation)}$$

Then $c_{kj} \approx t$ for all $k, j$, and the Sinkhorn cost is approximately $t$. The marginal
constraints have no meaningful effect.

The only way the marginal constraints would help is if they could **prevent all costs from
being simultaneously large**. But $\phi$ can always accomplish this by rigid translation in
feature space: $\phi \to \phi + t \cdot e_1$, which shifts all points by the same vector and thus
does not change same-distribution distances but increases cross-distribution distances.

Wait -- actually, adding a constant vector does NOT change distances at all, since
$c_\phi(z,y) = \|\phi(z) - \phi(y)\|$ is translation-invariant. The correct exploit is:
$\phi(z) \to \phi(z) + t \cdot e_1$ for $z \in \operatorname{support}(q)$ only, i.e., a different transformation
for generated and data samples. Since $\phi$ is a single function $\mathbb{R}^d \to \mathbb{R}^d$, the question is
whether a single $\phi$ can map the supports of $p$ and $q$ far apart.

**Yes, it can.** As long as $\operatorname{support}(p)$ and $\operatorname{support}(q)$ are distinguishable (which they are
during training, since $q_\theta \neq p_{\mathrm{data}}$), a neural network $\phi$ can learn to map them to
arbitrarily separated regions. The key degeneracy:

$$\phi(x) = t \cdot \mathbf{1}\{x \in \operatorname{support}(q)\} \cdot e_1$$

This is achievable by a sufficiently expressive network and gives $c_{kj} = t$ for all $k,j$.

---

## 4. The Sinkhorn Divergence: Does Debiasing Help?

### 4.1. Definition

The Sinkhorn divergence removes the "entropic bias" from $W_\tau$:

$$S_\tau(q, p; \phi) = W_\tau(q, p; \phi) - \tfrac{1}{2} W_\tau(q, q; \phi) - \tfrac{1}{2} W_\tau(p, p; \phi)$$

This is motivated by the fact that $W_\tau(p, p) \neq 0$ in general (unlike true OT distances),
so the raw Sinkhorn distance is biased.

### 4.2. Boundedness Analysis

Under the Proposition 4 exploit ($\phi$ maps all $z_k$ to $t \cdot e_1$ and all $y_j$ to $0$):

**Cross term:** $W_\tau(q, p; \phi)$:
- All costs $c(z_k, y_j) = t$, coupling $\gamma = \mu \times \nu$, entropy $H = \log(MN)$
- $W_\tau(q, p) = t - \tau \log(MN)$

**Self-term $W_\tau(q, q; \phi)$:**
- $\phi(z_k) = t \cdot e_1$ for all $k$, so $c(z_k, z_{k'}) = 0$ for all $k, k'$
- All costs are $0$, so $W_\tau(q, q) = 0 - \tau \log(M^2) = -\tau \log(M^2)$

Wait, let us be more careful. $W_\tau(q,q) = \min_{\gamma} [\langle C, \gamma \rangle - \tau H(\gamma)]$
where $C_{kk'} = \|\phi(z_k) - \phi(z_{k'})\| = 0$ for all $k,k'$ (since all $z_k$ map to same point).
So $\langle C, \gamma \rangle = 0$ for any $\gamma$. The entropy is maximized at the product coupling
$\gamma = (1/M^2) \cdot \mathbf{1}$, giving $H = \log(M^2)$. Therefore:

$$W_\tau(q, q) = 0 - \tau \cdot \log(M^2) = -2 \tau \log M$$

Similarly:

$$W_\tau(p, p) = 0 - \tau \cdot \log(N^2) = -2 \tau \log N$$

**Sinkhorn divergence:**

$$S_\tau = [t - \tau \log(MN)] - \tfrac{1}{2}[-2 \tau \log M] - \tfrac{1}{2}[-2 \tau \log N]$$

$$= t - \tau \log(MN) + \tau \log M + \tau \log N$$

$$= t - \tau \log M - \tau \log N + \tau \log M + \tau \log N$$

$$= t$$

So **$S_\tau = t \to \infty$** as $t \to \infty$.

**The Sinkhorn divergence is ALSO unbounded** under the collapse exploit.

### 4.3. Why Debiasing Doesn't Help Here

The Sinkhorn divergence $S_\tau(p, q)$ has the nice property that $S_\tau(p, p) = 0$ (it is
a proper divergence). It also metrizes weak convergence and interpolates between MMD ($\tau \to \infty$)
and $W_1$ ($\tau \to 0$).

However, $S_\tau(p, q; \phi)$ retains the full geometric dependence on $\phi$. When $\phi$ maps the
two distributions to well-separated clusters, the cross-term $W_\tau(q,p)$ grows linearly in
the separation distance, while the self-terms remain near zero (or negative). The debiasing
subtracts the entropic bias (the $-\tau \log(MN)$ term) but does NOT subtract the geometric
separation.

This makes sense: $S_\tau$ is a DIVERGENCE between distributions. If $\phi$ maps $p$ and $q$ to be
far apart in feature space, $S_\tau(\phi_\# p, \phi_\# q)$ should be large. This is a feature
for fixed $\phi$, but a bug for $\max_\phi$ optimization.

---

## 5. Modifications: Can We Save the Sinkhorn Approach?

### 5.1. Squared Cost: $c = \|\phi(z) - \phi(y)\|^2$

With squared Euclidean cost, $c_\phi(z,y) = \|\phi(z) - \phi(y)\|^2$.

Under the collapse exploit: $c_{kj} = t^2$ for all $k,j$, and:
- $W_\tau(q, p) = t^2 - \tau \log(MN)$
- $S_\tau = t^2$

Scaling $\phi \to \alpha \cdot \phi$ gives $c \to \alpha^2 \cdot c$, so $\max_\phi S_\tau \sim \alpha^2 \to \infty$.

**Strictly worse** than the linear cost (faster divergence).

### 5.2. Lipschitz Constraint on $\phi$

If we constrain $\phi$ to be $L$-Lipschitz ($\|\phi(x) - \phi(x')\| \leq L \|x - x'\|$), then:

$$c_\phi(z_k, y_j) = \|\phi(z_k) - \phi(y_j)\| \leq L \|z_k - y_j\|$$

and:

$$W_\tau(q, p; \phi) \leq W_\tau(q, p; L \cdot \mathrm{id}) = L \cdot W_\tau(q, p; \mathrm{id})$$

where $\mathrm{id}$ is the identity feature map. This is bounded for fixed distributions (since
$W_\tau(q, p; \mathrm{id})$ is finite). However:

1. This is just the 1-Lipschitz constraint from WGAN / Kantorovich duality
2. It requires spectral normalization or gradient penalty -- the same heuristics we wanted to avoid
3. It constrains $\phi$ extrinsically, not through the Sinkhorn structure

So the Lipschitz constraint works but is **not a consequence of the joint coupling**.

### 5.3. Normalized Features + Sinkhorn

If we L2-normalize $\phi$ outputs (as in the current implementation), then:

$$\|\phi(z) - \phi(y)\| \leq \|\phi(z)\| + \|\phi(y)\| = 1 + 1 = 2$$

So all costs are bounded in $[0, 2]$, and:

$$W_\tau(q, p; \phi) \leq 2 - \tau \log(MN)$$

This is bounded! But the boundedness comes entirely from the normalization, not from
the Sinkhorn structure. The same bound holds for the decoupled softmax.

**However**, normalized features + Sinkhorn may still be **better in practice** than
normalized features + decoupled softmax:

1. **Better matching:** The Sinkhorn coupling ensures each data point receives equal mass,
   preventing mode dropping where many generated samples pile onto a few data points.

2. **More informative gradients:** The Sinkhorn corrections $\beta_j$ encode global demand
   information. Data points that are "underserved" get higher $\beta_j$, attracting more
   generated samples.

3. **Debiasing:** Using the Sinkhorn divergence $S_\tau$ instead of raw $W_\tau$ removes the
   sample-size-dependent bias, giving cleaner gradients for $\phi$.

These are practical advantages, even though the theoretical boundedness question is not
resolved by the Sinkhorn structure alone.

### 5.4. Relative Cost / Cost Normalization

What if we normalize the cost matrix before Sinkhorn?

$$\hat{C}_{kj} = c_{kj} / (\max_{k,j} c_{kj} + \epsilon)$$

or

$$\hat{C}_{kj} = c_{kj} / (\operatorname{mean}_{k,j} c_{kj} + \epsilon)$$

This makes the costs scale-invariant and bounds the Sinkhorn distance. But it introduces
a new non-differentiable normalization (the max or mean), and it is unclear how the
gradients through this normalization interact with $\phi$ optimization.

The existing distance normalization in the code (Eq. 21 of the paper):

$$S = (1/\sqrt{D}) \cdot \mathbb{E}[\mathrm{dist}], \text{ with stop-gradient}$$

is exactly this type of approach, applied to the decoupled formulation.

### 5.5. Doubly Stochastic Constraint (Without the Cost)

A different approach: instead of entropy-regularizing the transport cost, directly
constrain the weight matrix to be doubly stochastic:

$$V(z_k) = \sum_j P_{kj} (y_j - z_k)$$

where $P$ is the (entropy-regularized) doubly stochastic matrix closest to the kernel:

$$P = \operatorname{argmin}_{P \in \mathrm{DS}(\mu,\nu)} D_{\mathrm{KL}}(P \| K)$$

where $K_{kj} = \exp(-c_{kj}/\tau)$. This is equivalent to the Sinkhorn coupling and gives
the same $\gamma^*_{kj} = u_k K_{kj} v_j$.

The point is that the drifting field $V$ depends on $P$ (not on the Sinkhorn distance value),
and $P$ is always well-defined and bounded (its entries are in $[0, 1]$). The FIELD is bounded
even when the OBJECTIVE is not.

---

## 6. The Drifting Field from the Sinkhorn Coupling

### 6.1. Barycentric Projection

Even though $\max_\phi W_\tau$ is unbounded, the Sinkhorn coupling $\gamma^*$ is always well-defined
for fixed $\phi$. The drifting field derived from the Sinkhorn coupling is:

**Definition (Sinkhorn Drifting Field):**

$$V(z_k) = T(z_k) - z_k$$

where $T$ is the barycentric projection:

$$T(z_k) = \sum_j w_{kj} y_j, \quad w_{kj} = \gamma^*_{kj} / \left(\sum_{j'} \gamma^*_{kj'}\right) = \gamma^*_{kj} / \mu_k$$

Since $\mu_k = 1/M$, we have $w_{kj} = M \cdot \gamma^*_{kj}$, and:

$$T(z_k) = M \cdot \sum_j \gamma^*_{kj} y_j$$

Substituting the Sinkhorn form $\gamma^*_{kj} = u_k K_{kj} v_j$:

$$T(z_k) = M \cdot u_k \cdot \sum_j K_{kj} v_j \cdot y_j$$

$$= \left(M \cdot u_k \cdot \sum_j K_{kj} v_j\right) \cdot \left[\sum_j \frac{K_{kj} v_j}{\sum_{j'} K_{kj'} v_{j'}} \cdot y_j\right]$$

$$= 1 \cdot \sum_j \operatorname{softmax}_j(\beta_j - c_{kj}/\tau) \cdot y_j$$

where we used the row marginal constraint $M \cdot u_k \cdot \sum_j K_{kj} v_j = 1$.

So:

$$\boxed{T(z_k) = \sum_j \operatorname{softmax}_j(\beta_j - c_{kj}/\tau) \cdot y_j}$$

$$\boxed{V(z_k) = \sum_j \operatorname{softmax}_j(\beta_j - c_{kj}/\tau) \cdot (y_j - z_k)}$$

This is exactly the standard softmax drifting field with the logits shifted by the Sinkhorn
dual variables $\beta_j = \log v_j$.

### 6.2. Interpretation of the Sinkhorn Corrections

The Sinkhorn corrections $\beta_j$ act as "prices" for each data point $y_j$:

- **High $\beta_j$:** Data point $y_j$ is "underserved" (not enough generated samples nearby).
  The correction increases the effective weight of $y_j$ in the softmax, attracting more
  generated samples toward it.

- **Low $\beta_j$:** Data point $y_j$ is "overserved" (too many generated samples nearby).
  The correction decreases its weight, pushing generated samples to explore elsewhere.

This is precisely the **load balancing** property of optimal transport: the Sinkhorn
coupling prevents mode collapse by ensuring each data point receives its fair share of
generated samples.

### 6.3. Comparison with the Decoupled Field

The standard (decoupled) drifting field is:

$$V_{\mathrm{decoupled}}(z_k) = \sum_j \operatorname{softmax}_j(-c_{kj}/\tau) \cdot (y_j - z_k) - \sum_{k'} \operatorname{softmax}_{k'}(-c_{kk'}/\tau) \cdot (z_{k'} - z_k)$$

The Sinkhorn field is:

$$V_{\mathrm{sinkhorn}}(z_k) = \sum_j \operatorname{softmax}_j(\beta_j - c_{kj}/\tau) \cdot (y_j - z_k)$$

Key differences:
1. **No explicit repulsion term:** The marginal constraints implicitly handle repulsion
   by redistributing mass. When multiple $z_k$ compete for the same $y_j$, the Sinkhorn
   corrections reduce $y_j$'s effective weight and increase other data points' weights.

2. **Global coordination:** The decoupled field computes each $z_k$'s drift independently.
   The Sinkhorn field coordinates all $z_k$ simultaneously through the shared dual variables.

3. **Consistent allocation:** The decoupled field can send multiple $z_k$ toward the same $y_j$.
   The Sinkhorn field approximately partitions the data among generated samples.

### 6.4. The Repulsion-Free Formulation

An attractive feature of the Sinkhorn drifting field is that it has no explicit $V^-$ term.
In the decoupled formulation:

$$V = V^+ - V^-$$

The $V^-$ term (repulsion from other generated samples) is necessary to prevent mode collapse.
In the Sinkhorn formulation, the marginal constraints replace this explicit repulsion.

However, in practice, the Sinkhorn field may need augmentation. The barycentric projection
only provides the "attraction" direction. To get a proper velocity field, one might consider:

$$V(z_k) = T(z_k) - z_k - [T^-(z_k) - z_k]$$

where $T^-(z_k) = \sum_{k'} w^-_{kk'} z_{k'}$ is a separate Sinkhorn barycentric projection
for the self-transport $q \to q$. This gives the Sinkhorn divergence version of the field.

---

## 7. Honest Assessment: Does This Direction Solve the Problem?

### 7.1. Summary of Results

| Property | Decoupled Softmax | Sinkhorn Coupling | Sinkhorn Divergence |
|----------|------------------|-------------------|---------------------|
| $\max_\phi$ bounded? | NO ($\tau \log N$) | NO ($t \to \infty$) | NO ($t \to \infty$) |
| Well-defined field for fixed $\phi$? | YES | YES | YES |
| Load balancing? | NO | YES | YES |
| Debiased? | NO | NO | YES |
| Requires repulsion term? | YES ($V^-$) | NO (marginal constraints) | Partial (self-terms) |

### 7.2. The Core Negative Result

**The joint coupling does NOT provide implicit regularization on $\phi$.**

The fundamental reason is simple and deep:

1. Entropy regularization controls how DISTRIBUTED the coupling is. High entropy means
   the coupling is spread out; low entropy means it is concentrated. The entropy term
   penalizes concentrated matchings.

2. But entropy regularization does NOT control the SCALE of costs. If all costs are
   uniformly large ($c_{kj} = t$ for all $k,j$), the entropy-maximizing coupling is the
   product coupling $\gamma = \mu \times \nu$, which trivially satisfies the marginal constraints.
   The transport cost is $t$ regardless of the coupling.

3. The marginal constraints control how mass is ALLOCATED (each source sends $1/M$, each
   target receives $1/N$), but they cannot control the cost of transporting that mass.

4. A learned $\phi$ can always create a cost matrix that is (approximately) uniformly large,
   by mapping the two distributions to well-separated clusters. The joint structure cannot
   prevent this.

**In equation form:** For any joint coupling $\gamma \in \Pi(\mu, \nu)$:

$$\sum_{k,j} \gamma_{kj} c_{kj} \geq \min_{k,j} c_{kj} \quad \text{(since } \gamma \text{ entries sum to 1)}$$

If $\phi$ maps the distributions far apart, $\min_{k,j} c_{kj} = t \gg 0$, and no choice of
$\gamma$ can reduce the transport cost below $t$. The marginal constraints are irrelevant
when the cost matrix has a high floor.

### 7.3. When the Joint Coupling DOES Help

The Sinkhorn coupling provides advantages in a different regime: when $\phi$ is FIXED
(or constrained), the joint coupling gives better sample-level behavior:

1. **Mode coverage:** The marginal constraints ensure every data point $y_j$ receives its
   share of generated samples, preventing mode dropping.

2. **Smoother gradients:** The globally coordinated weights provide more informative
   gradients for the generator $f_\theta$ than independently computed softmax weights.

3. **No attraction-repulsion imbalance:** The decoupled $V^+ - V^-$ can have numerical
   issues when the attraction and repulsion nearly cancel. The Sinkhorn field avoids this.

These are **practical** benefits that make the Sinkhorn drifting field attractive even
though it does not solve the $\phi$-boundedness problem.

### 7.4. What IS Needed for Boundedness

For $\max_\phi$ to be bounded, we need a constraint that limits the GEOMETRY of $\phi$, not just
the COMBINATORICS of the coupling. The only approaches that work are:

1. **Feature normalization:** $\|\phi(x)\| = 1$, giving $c_\phi \leq 2$. This is the current approach.

2. **Lipschitz constraint:** $\|\phi(x) - \phi(y)\| \leq L \|x - y\|$. This requires spectral
   normalization or similar techniques.

3. **Kernel constraint:** $\phi \in$ RKHS with bounded norm, giving bounded MMD-type objectives.

4. **Architecture constraint:** Use a fixed $\phi$ (e.g., random features) with only the
   temperature or scale as a learnable parameter.

None of these emerge naturally from the Sinkhorn structure. The joint coupling is a
constraint on the MATCHING (combinatorial structure), while boundedness requires a
constraint on the FEATURES (geometric structure). These are fundamentally different
types of constraints.

---

## 8. Practical Recommendations

Despite the negative theoretical result, the Sinkhorn drifting field has practical value.
Here is a recommended approach combining the best of both worlds:

### 8.1. Normalized Features + Sinkhorn Coupling

Use $\phi$ with L2-normalized outputs (for boundedness) AND Sinkhorn coupling (for load balancing):

1. Compute $\phi(z_k)$, $\phi(y_j)$ with $\|\phi(\cdot)\| = 1$
2. Compute costs $c_{kj} = \|\phi(z_k) - \phi(y_j)\|$ in $[0, 2]$
3. Run Sinkhorn iterations to get dual variables $(\alpha_k, \beta_j)$
4. Compute drifting field: $V(z_k) = \sum_j \operatorname{softmax}_j(\beta_j - c_{kj}/\tau) \cdot (y_j - z_k)$
5. Generator update: minimize $\|x - (x + V(x))\|^2$

This combines:
- Boundedness from normalization ($\max_\phi W_\tau \leq 2 - \tau \log(MN)$)
- Load balancing from Sinkhorn (each $y_j$ receives equal mass)
- No explicit repulsion term needed

### 8.2. Sinkhorn Divergence Loss for $\phi$

For training $\phi$, use the Sinkhorn divergence as the loss:

$$\max_\phi S_\tau(q, p; \phi) = W_\tau(q,p;\phi) - W_\tau(q,q;\phi)/2 - W_\tau(p,p;\phi)/2$$

This is debiased ($S_\tau(p,p) = 0$) and provides cleaner gradients than the raw Sinkhorn
distance. With normalized $\phi$, the loss is bounded in $[0, 2]$.

### 8.3. Implementation Note

The existing `sinkhorn_drifting` function in train_drifting.py implements a version of this:
- Log-domain Sinkhorn for numerical stability
- Separate Sinkhorn for positive ($z \to y$) and negative ($z \to z$) couplings
- Row-normalized couplings for barycentric weights

The key insight from this analysis: the Sinkhorn coupling in the code is already providing
implicit load-balancing benefits, even though it does not solve the boundedness problem.
The L2-normalization of $\phi$ (`normalize=True` in PhiNet) is what provides boundedness.

---

## 9. Connection to the Broader Literature

### 9.1. Sinkhorn Divergences in Generative Models

The use of Sinkhorn divergences for generative modeling has been explored by:

- Genevay et al. (2018): "Learning Generative Models with Sinkhorn Divergences" -- used $S_\tau$
  as a loss function for training generative models, but with fixed features (no learned $\phi$).

- Salimans et al. (2018): "Improving GANs Using Optimal Transport" -- used mini-batch OT
  for matching generator outputs to data.

Our setting differs because $\phi$ is learned, introducing the unboundedness issue.

### 9.2. Dual Formulation and Kantorovich Potentials

The dual of the entropy-regularized OT problem is:

$$W_\tau(p, q) = \max_{f, g} \left[ \mathbb{E}_p[f] + \mathbb{E}_q[g] - \tau \, \mathbb{E}_{p \times q}\left[\exp\left(\frac{f(y) + g(z) - c(z,y)}{\tau}\right) - 1\right] \right]$$

The optimal $(f^*, g^*)$ are the Kantorovich potentials, related to the Sinkhorn dual variables.
For the Sinkhorn divergence, the dual is:

$$S_\tau(p, q) = \max_{f, g} \left[ \mathbb{E}_p[f] + \mathbb{E}_q[g] - \tau \, \mathbb{E}_{p \times q}\left[\exp\left(\frac{f + g - c}{\tau}\right)\right] + \frac{\tau}{2} \, \mathbb{E}_{p \times p}\left[\exp\left(\frac{f + f' - c}{\tau}\right)\right] + \frac{\tau}{2} \, \mathbb{E}_{q \times q}\left[\exp\left(\frac{g + g' - c}{\tau}\right)\right] \right]$$

(This is schematic; the exact form involves $c$-transforms.) The key point: these duals
are over FUNCTIONS $f, g$, not over feature maps $\phi$. When $\phi$ is also optimized, we have
a three-player optimization that is more complex.

### 9.3. Relationship to the Drifting Framework

In the original drifting framework, the witness function $\Phi = \operatorname{LSE}_+ - \operatorname{LSE}_-$ gives the
velocity field via $V(x) = \nabla_x \Phi(x)$. The Sinkhorn approach replaces this with:

$$V(z_k) = \nabla_{z_k} \left[\sum_j \gamma^*_{kj}(\phi) \, c_\phi(z_k, y_j)\right]$$

where the gradient is taken with respect to $z_k$ for fixed $\gamma^*$ (computed with no_grad).
This is the barycentric projection approach, and it connects the Sinkhorn coupling to
the drifting field framework.

---

## 10. Conclusions

### What We Established

1. The entropy-regularized OT (Sinkhorn) formulation replaces two independent entropy-
   regularized weight vectors with a single entropy-regularized coupling matrix.

2. The Sinkhorn optimal coupling has the form $\gamma^*_{kj} = u_k \exp(-c_{kj}/\tau) v_j$,
   giving row-conditional weights that are softmax with Sinkhorn corrections.

3. **$\max_\phi W_\tau(q, p; \phi)$ is UNBOUNDED.** The exploit: $\phi$ maps all data to one point
   and all generated samples to another at distance $t$, giving a constant cost matrix with
   transport cost $t \to \infty$. The marginal constraints are trivially satisfied.

4. **The Sinkhorn divergence $S_\tau$ is also unbounded** under the same exploit: the cross
   term grows as $t$ while the self-terms vanish.

5. Boundedness requires constraints on the GEOMETRY of $\phi$ (normalization, Lipschitz),
   not on the COMBINATORICS of the coupling (marginal constraints).

### What the Sinkhorn Coupling DOES Provide

1. Load balancing (each data point receives equal mass)
2. Implicit repulsion through marginal constraints (no explicit $V^-$ needed)
3. Global coordination of generated samples (through shared dual variables)
4. Cleaner practical behavior when combined with feature normalization

### The Honest Answer

**Direction 2 does NOT solve the $\phi$-boundedness problem.** The joint coupling structure
provides excellent practical properties (load balancing, implicit repulsion, coordination)
but cannot constrain the geometric scale of learned features. For that, we still need
explicit feature normalization or Lipschitz constraints.

The recommended approach is: **normalized $\phi$ + Sinkhorn coupling**, which gets boundedness
from normalization and all the practical benefits from the coupling structure. This is
a principled combination, even though no single mechanism provides both properties.

---

## Appendix A: Detailed Computation of the Sinkhorn Distance for Constant Cost

Let $c_{kj} = t$ for all $k \in \{1,\ldots,M\}$, $j \in \{1,\ldots,N\}$. The marginals are
$\mu = (1/M,\ldots,1/M)$ and $\nu = (1/N,\ldots,1/N)$.

The entropy-regularized OT:

$$W_\tau = \min_{\gamma \in \Pi(\mu,\nu)} \left[ \sum_{kj} \gamma_{kj} \, t - \tau H(\gamma) \right] = t - \tau \max_{\gamma \in \Pi(\mu,\nu)} H(\gamma)$$

The maximum entropy coupling subject to marginals $\mu$, $\nu$ is the product coupling:

$$\gamma^*_{kj} = \mu_k \nu_j = 1/(MN)$$

This can be verified by Lagrange multipliers: the entropy $H(\gamma) = -\sum \gamma_{kj} \log \gamma_{kj}$
is strictly concave, and the product coupling is the unique maximizer subject to marginal
constraints (it is the maximum entropy distribution with given marginals, by the well-known
result from information theory).

The entropy of the product coupling:

$$H(\gamma^*) = -\sum_{kj} \frac{1}{MN} \log \frac{1}{MN} = MN \cdot \frac{1}{MN} \cdot \log(MN) = \log(MN)$$

Therefore:

$$W_\tau = t - \tau \log(MN)$$

For the self-transport $W_\tau(q, q)$: cost $c_{kk'} = 0$ for all $k, k'$. Then:

$$W_\tau(q,q) = 0 - \tau \max_{\gamma} H(\gamma) = -\tau \log(M^2) = -2 \tau \log M$$

where $\gamma \in \Pi(\mu, \mu)$ and the max entropy coupling is $\gamma_{kk'} = 1/M^2$.

The Sinkhorn divergence:

$$S_\tau = W_\tau(q,p) - W_\tau(q,q)/2 - W_\tau(p,p)/2$$

$$= [t - \tau \log(MN)] - [-2 \tau \log M]/2 - [-2 \tau \log N]/2$$

$$= t - \tau \log M - \tau \log N + \tau \log M + \tau \log N$$

$$= t$$

## Appendix B: Verifying the Sinkhorn Solution for Constant Kernel

When $K_{kj} = \exp(-t/\tau) = c$ (constant) for all $k,j$, the Sinkhorn iterations converge in
one step:

Starting from $u^{(0)} = \mathbf{1}_M$, $v^{(0)} = \mathbf{1}_N$:

$$u^{(1)}_k = \mu_k / \left(\sum_j K_{kj} v^{(0)}_j\right) = (1/M) / (N \cdot c) = 1/(MNc)$$

$$v^{(1)}_j = \nu_j / \left(\sum_k u^{(1)}_k K_{kj}\right) = (1/N) / (M \cdot (1/(MNc)) \cdot c) = (1/N) / (1/N) = 1$$

Then:

$$u^{(2)}_k = (1/M) / (N \cdot c \cdot 1) = 1/(MNc) = u^{(1)}_k$$

Converged. The coupling:

$$\gamma^*_{kj} = u_k K_{kj} v_j = (1/(MNc)) \cdot c \cdot 1 = 1/(MN)$$

confirming $\gamma^* = \mu \times \nu$ (the product coupling), as expected.

## Appendix C: Why Marginal Constraints Cannot Control Cost Scale

**Formal statement:** Let $C$ be any cost matrix with $\min_{kj} C_{kj} = c_{\min}$. Then for any
$\gamma \in \Pi(\mu, \nu)$ with $\sum_k \mu_k = \sum_j \nu_j = 1$:

$$\sum_{kj} \gamma_{kj} C_{kj} \geq c_{\min} \cdot \sum_{kj} \gamma_{kj} = c_{\min}$$

This is because $\gamma_{kj} \geq 0$ and $\sum_{kj} \gamma_{kj} = 1$ (for probability marginals).

When $\phi$ maps the supports of $p$ and $q$ to be separated by distance at least $t$, we have
$c_{\min} \geq t$, and therefore $W_\tau \geq t - \tau H_{\max}$ where $H_{\max} = \log(MN)$. Since $t$ is unbounded,
so is $W_\tau$.

The marginal constraints do constrain the coupling ($\gamma$ must distribute mass correctly),
but they cannot reduce the cost below the minimum entry of the cost matrix. This is the
fundamental reason why joint coupling cannot compensate for an unconstrained $\phi$.
