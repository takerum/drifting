# Direction 1: Full Entropy-Regularized Energy Distance (All Three $\operatorname{MMD}$ Terms)

## Motivation and Setup

The existing framework defines the **selection potential** (witness function):

$$\Phi(x) = \operatorname{LSE}_\tau(\{s(x, y_j)\}) - \operatorname{LSE}_\tau(\{s(x, z_k)\})$$

where $s(x,y) = -\|x - y\|$ and $\operatorname{LSE}_\tau(\{a_i\}) = \tau \log \sum_i \exp(a_i / \tau)$.

When we introduce learned features $\phi$ and optimize $\max_\phi \Phi_\phi(x)$ (or $\max_\phi \|V_\phi\|^2$), the objective is **unbounded** (Prop 4 of the note: supremum = $\tau \log N$). The exploit: $\phi$ collapses $x$ and all data $\{y_j\}$ to one point and sends other generated samples to infinity.

**Core idea of this direction**: The witness function $\Phi(x)$ corresponds to only the **cross-terms** of the $\operatorname{MMD}$. The full $\operatorname{MMD}^2$ has three terms, and the **self-terms** might act as natural regularizers, preventing the collapse exploit.

---

## 1. The Full $\operatorname{MMD}^2$ with Entropy-Regularized Kernel

### 1.1 Standard $\operatorname{MMD}^2$

For distributions $p$ (data) and $q$ (generator) with kernel $k$:

$$\operatorname{MMD}^2(p, q; k) = \mathbb{E}_{y,y' \sim p}[k(y,y')] - 2\,\mathbb{E}_{y \sim p, z \sim q}[k(y,z)] + \mathbb{E}_{z,z' \sim q}[k(z,z')]$$

We denote the three terms:
- **Self-p**: $A(p; k) := \mathbb{E}_{y,y' \sim p}[k(y,y')]$
- **Cross**: $B(p,q; k) := \mathbb{E}_{y \sim p, z \sim q}[k(y,z)]$
- **Self-q**: $C(q; k) := \mathbb{E}_{z,z' \sim q}[k(z,z')]$

So $\operatorname{MMD}^2 = A - 2B + C$.

### 1.2 The Entropy-Regularized Kernel

Starting from the base similarity $s_\phi(x,y) = -\|\phi(x) - \phi(y)\|$, the entropy regularization exponentiates it:

$$k_\tau^\phi(x, y) := \exp\!\Big(\frac{s_\phi(x,y)}{\tau}\Big) = \exp\!\Big(-\frac{\|\phi(x) - \phi(y)\|}{\tau}\Big)$$

This is the **Laplacian kernel** in feature space with bandwidth $\tau$.

**Key property**: For all $\phi$, for all $x, y$:
$$0 < k_\tau^\phi(x, y) \leq 1$$

with $k_\tau^\phi(x,y) = 1$ iff $\phi(x) = \phi(y)$, and $k_\tau^\phi(x,y) \to 0$ as $\|\phi(x) - \phi(y)\| \to \infty$.

### 1.3 Full Objective

We define the **full entropy-regularized Energy Distance** (in the $\operatorname{MMD}^2$ sense):

$$\mathcal{L}(\phi) := \operatorname{MMD}^2_\tau(p, q; \phi) = A(\phi) - 2B(\phi) + C(\phi)$$

where:
- $A(\phi) = \mathbb{E}_{y,y' \sim p}\big[\exp(-\|\phi(y) - \phi(y')\|/\tau)\big]$
- $B(\phi) = \mathbb{E}_{y \sim p,\, z \sim q}\big[\exp(-\|\phi(y) - \phi(z)\|/\tau)\big]$
- $C(\phi) = \mathbb{E}_{z,z' \sim q}\big[\exp(-\|\phi(z) - \phi(z')\|/\tau)\big]$

The $\phi$-optimization problem is:

$$\max_\phi\; \mathcal{L}(\phi) = \max_\phi\; \big[A(\phi) - 2B(\phi) + C(\phi)\big]$$

### 1.4 Empirical Version

Given data samples $\{y_1, \ldots, y_M\} \sim p$ and generated samples $\{z_1, \ldots, z_N\} \sim q$:

$$\hat{A}(\phi) = \frac{1}{M(M-1)} \sum_{j \neq j'} \exp\!\Big(-\frac{\|\phi(y_j) - \phi(y_{j'})\|}{\tau}\Big)$$

$$\hat{B}(\phi) = \frac{1}{MN} \sum_{j,k} \exp\!\Big(-\frac{\|\phi(y_j) - \phi(z_k)\|}{\tau}\Big)$$

$$\hat{C}(\phi) = \frac{1}{N(N-1)} \sum_{k \neq k'} \exp\!\Big(-\frac{\|\phi(z_k) - \phi(z_{k'})\|}{\tau}\Big)$$

(We exclude diagonal terms $j = j'$ and $k = k'$ in the self-terms, as is standard for U-statistic estimators of $\operatorname{MMD}^2$.)

---

## 2. Connection to Entropy Regularization

### 2.1 The $\operatorname{LSE}$ as Entropy-Regularized Maximum

Recall from the note:

$$\operatorname{LSE}_\tau(\{a_i\}_{i=1}^n) = \tau \log \sum_{i=1}^n \exp(a_i/\tau) = \max_{w \in \Delta_n} \Big[\sum_i w_i a_i + \tau H(w)\Big]$$

where $H(w) = -\sum_i w_i \log w_i$ is the entropy and $\Delta_n$ is the probability simplex. The maximizer is the $\operatorname{softmax}$:

$$w_i^* = \frac{\exp(a_i/\tau)}{\sum_{i'} \exp(a_{i'}/\tau)}$$

### 2.2 $\operatorname{softmax}$ Weights as Normalized Kernel Values

For the positive-term $\operatorname{softmax}$ weights in the drifting field:

$$w_j^+(x) = \frac{\exp(s_\phi(x, y_j)/\tau)}{\sum_{j'} \exp(s_\phi(x, y_{j'})/\tau)} = \frac{k_\tau^\phi(x, y_j)}{\sum_{j'} k_\tau^\phi(x, y_{j'})}$$

So the $\operatorname{softmax}$ weights are **self-normalized kernel values**. The kernel $k = \exp(s/\tau)$ is the **unnormalized** version.

### 2.3 The Unifying Exponential Map

Both objects arise from exponentiating the similarity:

| Object | Formula | Role |
|--------|---------|------|
| Kernel value | $k_\tau^\phi(x,y) = \exp(s_\phi(x,y)/\tau)$ | Pairwise affinity in $[0,1]$ |
| $\operatorname{softmax}$ weight | $w_j^+(x) = k_\tau^\phi(x,y_j) / \sum_{j'} k_\tau^\phi(x,y_{j'})$ | Normalized selection weight |
| $\operatorname{MMD}$ cross-term | $B = \mathbb{E}[k_\tau^\phi(y,z)]$ | Average kernel affinity |
| Witness function | $\Phi(x) = \tau \log \sum_j k_\tau^\phi(x,y_j) - \tau \log \sum_k k_\tau^\phi(x,z_k)$ | Log-partition ratio |

The witness $\Phi(x)$ involves **log-sum** of kernel values. The $\operatorname{MMD}^2$ involves **arithmetic mean** of kernel values. Both use the same exponential map $s \mapsto \exp(s/\tau)$, but aggregate differently.

### 2.4 Important Distinction

The witness function $\Phi(x) = \operatorname{LSE}_\tau(s(x,y_j)) - \operatorname{LSE}_\tau(s(x,z_k))$ is **not** the same as $A - 2B + C$. More precisely:

- The witness evaluated at a point $x$ is: $\Phi(x) = \tau \log \sum_j k(x,y_j) - \tau \log \sum_k k(x,z_k)$
- The $\operatorname{MMD}^2$ is: $\operatorname{mean}_{j,j'} k(y_j, y_{j'}) - 2 \cdot \operatorname{mean}_{j,k} k(y_j, z_k) + \operatorname{mean}_{k,k'} k(z_k, z_{k'})$

The witness is a **pointwise** function evaluated at each $x$; the $\operatorname{MMD}^2$ is a **global** scalar. The note's Prop 4 exploited $\max_\phi \Phi_\phi(x)$, which is a pointwise optimization. Here we consider $\max_\phi \operatorname{MMD}^2_\tau(p,q;\phi)$, a global optimization.

---

## 3. Boundedness of $\max_\phi \operatorname{MMD}^2_\tau$

### 3.1 Elementary Bound

**Proposition 1.** For all feature maps $\phi$ (with no constraints whatsoever):

$$0 \leq \operatorname{MMD}^2_\tau(p, q; \phi) \leq 2$$

**Proof.**

*Upper bound.* Since $k_\tau^\phi(x,y) \in [0,1]$:
- $A(\phi) \leq 1$
- $B(\phi) \geq 0$
- $C(\phi) \leq 1$

Therefore $\operatorname{MMD}^2 = A - 2B + C \leq 1 - 0 + 1 = 2$. $\square$

*Lower bound.* The Laplacian kernel $k_\tau^\phi(x,y) = \exp(-\|\phi(x) - \phi(y)\|/\tau)$ is a **positive definite kernel** on the input space $\mathcal{X}$ (for any fixed $\phi$). This is because $\exp(-\|u-v\|/\tau)$ is positive definite on any Hilbert space (it is the characteristic function of a Cauchy distribution, or more directly, it is the Laplace kernel which is well-known to be p.d.). Therefore, for any probability measures $p, q$:

$$\operatorname{MMD}^2(p, q; k_\tau^\phi) \geq 0$$

This follows from the RKHS representation: $\operatorname{MMD}^2 = \|\mu_p - \mu_q\|_{\mathcal{H}_k}^2 \geq 0$ where $\mu_p$ is the kernel mean embedding of $p$. $\square$

**Remark.** The upper bound of 2 is **tight** and can be approached (see Section 4 below). But importantly, it is **finite** and does not depend on $\phi$. This is in contrast to $\max_\phi \Phi_\phi(x) = \tau \log N$ (Prop 4 of the note), which grows with $N$.

### 3.2 A Tighter Analysis

Can we get a tighter bound? Not in general. Consider $p = \delta_a$, $q = \delta_b$ with $a \neq b$. Then:
- $A = k(a,a) = 1$
- $B = k(a,b) = \exp(-\|\phi(a) - \phi(b)\|/\tau) \to 0$ as $\|\phi(a)-\phi(b)\| \to \infty$
- $C = k(b,b) = 1$
- $\operatorname{MMD}^2 = 1 - 0 + 1 = 2$

So the bound of 2 is achievable (in the limit). For continuous distributions, the empirical self-terms have diagonal exclusion, and the bound depends on the sample size, but asymptotically it approaches 2.

---

## 4. Checking the Proposition 4 Exploit

### 4.1 Recap of the Exploit

The Prop 4 exploit for the witness function was: given data $\{y_1, \ldots, y_M\}$ and generated samples $\{z_1, \ldots, z_N\}$, construct $\phi$ such that:
- $\phi(x) = \phi(y_j) = 0$ for all $j$ and for the query point $x$
- $\phi(z_k) = t e_1$ for $k \neq 1$ (some specific $z_1$ is also mapped to 0)

This made $\operatorname{LSE}(s(x,y)) \to 0$ (all distances zero) and $\operatorname{LSE}(s(x,z)) \to -t/\tau + \text{small}$ (all but one $z_k$ are far away), yielding $\Phi(x) \to +\infty$.

### 4.2 Applying the Exploit to Full $\operatorname{MMD}^2$

Let us carefully compute all three terms under the same exploit. We will be more precise: set

$$\phi(y_j) = 0 \quad \forall j, \qquad \phi(z_1) = 0, \qquad \phi(z_k) = t e_1 \quad \forall k \geq 2$$

and examine $t \to \infty$.

**Self-p term** $\hat{A}$:

$$\hat{A} = \frac{1}{M(M-1)} \sum_{j \neq j'} \exp\!\Big(-\frac{\|\phi(y_j) - \phi(y_{j'})\|}{\tau}\Big) = \frac{1}{M(M-1)} \sum_{j \neq j'} \exp(0) = 1$$

All data points are mapped to the same location, so all pairwise kernel values are 1.

**Cross term** $\hat{B}$:

$$\hat{B} = \frac{1}{MN} \sum_{j,k} k(\phi(y_j), \phi(z_k))$$

- For $k = 1$: $\phi(z_1) = 0 = \phi(y_j)$, so $k = 1$. Contributes $M \cdot 1 / (MN) = 1/N$.
- For $k \geq 2$: $\|\phi(y_j) - \phi(z_k)\| = t$, so $k = e^{-t/\tau} \to 0$. Contributes $M(N-1)e^{-t/\tau}/(MN) \to 0$.

$$\hat{B} \xrightarrow{t \to \infty} \frac{1}{N}$$

**Self-q term** $\hat{C}$:

$$\hat{C} = \frac{1}{N(N-1)} \sum_{k \neq k'} k(\phi(z_k), \phi(z_{k'}))$$

We need to count pairs:
- $(k,k') = (1, k')$ with $k' \geq 2$: $\|\phi(z_1) - \phi(z_{k'})\| = t$, so $k = e^{-t/\tau} \to 0$. Number of such ordered pairs: $2(N-1)$.
- $(k,k')$ with $k, k' \geq 2, k \neq k'$: $\|\phi(z_k) - \phi(z_{k'})\| = \|te_1 - te_1\| = 0$, so $k = 1$. Number of such ordered pairs: $(N-1)(N-2)$.

$$\hat{C} \xrightarrow{t \to \infty} \frac{(N-1)(N-2)}{N(N-1)} = \frac{N-2}{N} = 1 - \frac{2}{N}$$

**Full $\operatorname{MMD}^2$ under the exploit:**

$$\hat{\mathcal{L}} = \hat{A} - 2\hat{B} + \hat{C} \xrightarrow{t \to \infty} 1 - \frac{2}{N} + 1 - \frac{2}{N} = 2 - \frac{4}{N}$$

### 4.3 Interpretation

The Prop 4 exploit **nearly achieves** the upper bound of 2 for the full $\operatorname{MMD}^2$. As $N \to \infty$, the exploit yields $\operatorname{MMD}^2 \to 2$.

However, there is a crucial difference from the witness case:

| | Witness $\Phi(x)$ | Full $\operatorname{MMD}^2$ |
|---|---|---|
| Value under exploit | $\to +\infty$ (unbounded) | $\to 2$ (bounded) |
| Dependence on $N$ | $\tau \log N$ (grows) | $2 - 4/N$ (converges to 2) |
| Dependence on $\phi$ scaling | Unbounded | Bounded in $[0, 2]$ |

**The full $\operatorname{MMD}^2$ IS bounded** even under the worst-case $\phi$, but the exploit **still achieves (approximately) the maximum**. The boundedness is real but the maximum is still attainable by degenerate features.

### 4.4 Does the Bounded Maximum Matter?

Yes, for numerical stability and optimization: a bounded objective is better than an unbounded one. But the deeper question is: **does the optimal $\phi$ still correspond to a degenerate (collapsed) feature map?**

Under the exploit: $\phi$ maps all data to one point and all (but one) generated samples to another point. This is degenerate --- it destroys all structure in the data. The resulting "optimal" kernel is essentially a binary classifier: same-cluster pairs get $k = 1$, cross-cluster pairs get $k = 0$.

**This is problematic.** The $\phi$ that maximizes the full $\operatorname{MMD}^2$ still wants to be a binary classifier that maximally separates $p$ from $q$. The self-terms do NOT prevent this because:
- Self-p: mapping all data to one point gives $A = 1$ (maximum possible).
- Self-q: mapping all fake to one point gives $C \approx 1$ (near maximum).
- Cross: separating the two clusters gives $B \approx 0$ (minimum possible).

The self-terms are **maximized** (not penalized) by the collapse, because within-distribution kernel values are also maximized when all points in each distribution are mapped to the same location.

---

## 5. Deriving the Drifting Field from Full $\operatorname{MMD}^2$

### 5.1 Gradient of the Witness vs. Gradient of $\operatorname{MMD}^2$

The **witness function** of the kernel $\operatorname{MMD}$ is:

$$h(x) := \mathbb{E}_{y \sim p}[k(x, y)] - \mathbb{E}_{z \sim q}[k(x, z)]$$

Its gradient with respect to $x$ gives the drifting field direction:

$$\nabla_x h(x) = \mathbb{E}_{y \sim p}[\nabla_x k(x,y)] - \mathbb{E}_{z \sim q}[\nabla_x k(x,z)]$$

The full $\operatorname{MMD}^2$ is:

$$\operatorname{MMD}^2 = \mathbb{E}_{y,y'}[k(y,y')] - 2\,\mathbb{E}_{y,z}[k(y,z)] + \mathbb{E}_{z,z'}[k(z,z')]$$

### 5.2 Generator Gradient

For training the generator $f_\theta$, we need $\nabla_\theta \operatorname{MMD}^2$. Since $z = f_\theta(\varepsilon)$ and data $y$ does not depend on $\theta$:

- $\nabla_\theta A = 0$ (self-p term has no dependence on $\theta$)
- $\nabla_\theta B = \mathbb{E}_{y,\varepsilon}[\nabla_z k(y, z) \cdot \nabla_\theta f_\theta(\varepsilon)]$ (chain rule through $z$)
- $\nabla_\theta C = \mathbb{E}_{\varepsilon, \varepsilon'}[\nabla_{z} k(z, z') \cdot \nabla_\theta f_\theta(\varepsilon) + \nabla_{z'} k(z, z') \cdot \nabla_\theta f_\theta(\varepsilon')]$

So $\nabla_\theta \operatorname{MMD}^2 = -2 \nabla_\theta B + \nabla_\theta C$.

### 5.3 Drifting Field Interpretation

In the drifting framework, we compute a **field** $V(x)$ for each generated sample $x = z$ such that $x$ should move toward $x + \alpha V(x)$. This comes from the **functional derivative** of $\operatorname{MMD}^2$ with respect to $q$:

$$\frac{\delta\, \operatorname{MMD}^2}{\delta q}(x) = -2\,\mathbb{E}_{y \sim p}[k(x, y)] + 2\,\mathbb{E}_{z \sim q}[k(x, z)]$$

The generator wants to **minimize** $\operatorname{MMD}^2(p, q; \phi)$ with respect to $\theta$ (while **maximizing** over $\phi$). Minimizing means moving $x$ in the direction of $-\nabla_x \frac{\delta \operatorname{MMD}^2}{\delta q}(x)$, i.e., in the direction of:

$$V(x) \propto \nabla_x\Big[\mathbb{E}_{y \sim p}[k(x,y)] - \mathbb{E}_{z \sim q}[k(x,z)]\Big]$$

**This is exactly the gradient of the witness function $h(x)$.** The self-p term $A$ does not contribute because it does not depend on $x$. The self-q term $C$ contributes $2\mathbb{E}_{z}[k(x,z)]$ to the functional derivative, which gives the repulsion term $-\nabla_x \mathbb{E}_z[k(x,z)]$.

So the drifting field for the full $\operatorname{MMD}^2$ is:

$$V(x) = \sum_j w_j^+ \cdot \frac{y_j - x}{\|y_j - x\|} - \sum_k w_k^- \cdot \frac{z_k - x}{\|z_k - x\|}$$

where (using the Laplacian kernel gradient):

$$\nabla_x k_\tau(x, y) = \frac{1}{\tau} k_\tau(x,y) \cdot \frac{y - x}{\|y - x\|}$$

and the weights are proportional to $k_\tau(x, y_j)$ and $k_\tau(x, z_k)$ respectively.

**Conclusion for the drifting field**: The gradient of the full $\operatorname{MMD}^2$ with respect to $x$ gives the **same** attraction-repulsion structure as the witness-based field. The self-terms only affect the **global** $\phi$-optimization, not the per-sample drifting direction.

### 5.4 With $\operatorname{softmax}$ Normalization

If we use $\operatorname{softmax}$-normalized weights (as in the existing drifting framework) rather than raw kernel weights, the drifting field becomes:

$$V(x) = \sum_j \operatorname{softmax}_j\!\Big(-\frac{\|\phi(x) - \phi(y_j)\|}{\tau}\Big) \cdot \frac{y_j - x}{\|y_j - x\|} - \sum_k \operatorname{softmax}_k\!\Big(-\frac{\|\phi(x) - \phi(z_k)\|}{\tau}\Big) \cdot \frac{z_k - x}{\|z_k - x\|}$$

This is the same as before. The full $\operatorname{MMD}^2$ does not change the per-sample drifting mechanism.

---

## 6. Collapse Immunity Check

### 6.1 Constant Feature Map

If $\phi(x) = c$ for all $x$ (complete collapse), then:

$$k_\tau^\phi(x, y) = \exp(-\|c - c\|/\tau) = 1 \quad \forall x, y$$

Therefore:
- $A = 1$, $B = 1$, $C = 1$
- $\operatorname{MMD}^2 = 1 - 2 + 1 = 0$

This is the **global minimum** of $\operatorname{MMD}^2$ (since $\operatorname{MMD}^2 \geq 0$). So the collapse $\phi = \text{const}$ is not a maximizer --- in fact, it is a minimizer.

**This is a good sign**: the $\phi$-optimization (maximization) drives $\phi$ away from collapse.

### 6.2 But the Exploit is Also Not Collapse

The Prop 4 exploit maps each distribution to a **different** constant, not the same constant. Data goes to 0, fake goes to $te_1$. This is "partial collapse" --- within-distribution collapse but between-distribution separation.

The full $\operatorname{MMD}^2$ **rewards** this partial collapse because:
- Within-distribution collapse: $A \to 1, C \to 1$ (high kernel values = good for maximizer)
- Between-distribution separation: $B \to 0$ (low cross-kernel = good for maximizer)

So the exploit gives $\operatorname{MMD}^2 \to 2$ which is the maximum. The self-terms don't penalize within-distribution collapse; they **reward** it.

---

## 7. Scaling Immunity Check

### 7.1 Feature Scaling: $\phi \to \alpha\phi$, $\alpha \to \infty$

Under $\phi \to \alpha\phi$:

$$k_\tau^{\alpha\phi}(x,y) = \exp\!\Big(-\frac{\alpha\|\phi(x) - \phi(y)\|}{\tau}\Big)$$

For $\phi(x) \neq \phi(y)$: $k \to 0$ as $\alpha \to \infty$.
For $\phi(x) = \phi(y)$: $k = 1$ always.

Let us analyze each term carefully. Assume $p \neq q$ and that $\phi$ is a reasonable (non-degenerate) feature map before scaling.

**Self-p term:**

$$A(\alpha\phi) = \mathbb{E}_{y,y' \sim p}\big[\exp(-\alpha\|\phi(y) - \phi(y')\|/\tau)\big]$$

For continuous $p$ with non-degenerate $\phi$, $\|\phi(y) - \phi(y')\| > 0$ for $y \neq y'$ (a.s.). Therefore $k(y,y') \to 0$ for all pairs $y \neq y'$.

In the empirical version with $M$ samples: all $M(M-1)$ off-diagonal pairs have $k \to 0$. So $\hat{A} \to 0$.

**Cross term:**

$$B(\alpha\phi) = \mathbb{E}_{y \sim p, z \sim q}\big[\exp(-\alpha\|\phi(y) - \phi(z)\|/\tau)\big] \to 0$$

(assuming $\phi(y) \neq \phi(z)$ a.s., which holds for continuous distributions with non-degenerate $\phi$).

**Self-q term:**

$$C(\alpha\phi) \to 0$$

by the same argument as self-p.

**Full $\operatorname{MMD}^2$:**

$$\operatorname{MMD}^2(\alpha\phi) = A(\alpha\phi) - 2B(\alpha\phi) + C(\alpha\phi) \to 0 - 0 + 0 = 0$$

### 7.2 Interpretation

Scaling a non-degenerate feature map to infinity sends the $\operatorname{MMD}^2$ to **zero** (the minimum), not to 2 (the maximum). This is because pure scaling eventually makes the kernel zero for all distinct pairs, collapsing to the "no information" regime.

**This is encouraging**: it means the $\phi$-optimization landscape does NOT have a runaway scaling direction. The maximum is achieved not by scaling $\phi$ up, but by carefully choosing $\phi$ to be a good discriminator.

### 7.3 The Rate of Convergence to Zero

The rates at which the three terms vanish depend on the distribution of pairwise distances:

- Let $d_{\min}^{pp} = \min_{y \neq y'} \|\phi(y) - \phi(y')\|$ (smallest within-$p$ distance)
- Let $d_{\min}^{pq} = \min_{y,z} \|\phi(y) - \phi(z)\|$ (smallest cross distance)
- Let $d_{\min}^{qq} = \min_{z \neq z'} \|\phi(z) - \phi(z')\|$ (smallest within-$q$ distance)

For each term, the dominant contribution as $\alpha \to \infty$ comes from the pair with smallest distance:

- $A \approx \exp(-\alpha d_{\min}^{pp}/\tau) \cdot (\text{multiplicity})$
- $B \approx \exp(-\alpha d_{\min}^{pq}/\tau) \cdot (\text{multiplicity})$
- $C \approx \exp(-\alpha d_{\min}^{qq}/\tau) \cdot (\text{multiplicity})$

If $d_{\min}^{pq} > \min(d_{\min}^{pp}, d_{\min}^{qq})$ (which is typically the case when $p \neq q$), then $B$ vanishes faster than $A$ and $C$. In this regime:

$$\operatorname{MMD}^2 \approx A + C - 2B \approx A + C \to 0^+$$

The $\operatorname{MMD}^2$ is still positive and vanishing, but the **witness** value $A - 2B + C$ does not blow up. The optimizer cannot exploit scaling.

### 7.4 The Exploit Revisited: Why It Works

The Prop 4 exploit avoids the "scaling to zero" problem by simultaneously:
1. **Collapsing** within-distribution distances to zero (so $A, C \to 1$, not $\to 0$)
2. **Separating** between-distribution distances to infinity (so $B \to 0$)

This is not "scaling" in the sense of $\phi \to \alpha\phi$. It is a carefully constructed $\phi$ that has **different behavior** for different inputs. The scaling analysis shows that uniform scaling does not help, but the exploit uses a non-uniform, discontinuous-like $\phi$.

---

## 8. Critical Assessment: Does This Direction Work?

### 8.1 What We Proved

1. **Boundedness**: $\max_\phi \operatorname{MMD}^2_\tau(p, q; \phi) \leq 2$. This is a strict improvement over the witness-based objective which was unbounded.

2. **Collapse immunity**: $\phi = \text{const}$ gives $\operatorname{MMD}^2 = 0$, the minimum. The optimizer moves away from collapse.

3. **Scaling immunity**: $\phi \to \alpha\phi$ sends $\operatorname{MMD}^2 \to 0$. No benefit from scaling.

4. **Same drifting field**: The per-sample gradient gives the same attraction-repulsion structure.

### 8.2 What Remains Problematic

The Prop 4 exploit **still achieves (approximately) the maximum**. The $\phi$ that maximizes the full $\operatorname{MMD}^2$ still wants to:
- Map all data points close together
- Map all generated points close together (but far from data)
- This is a **within-class collapse** + **between-class separation**

In other words, the optimal $\phi$ is essentially a binary classifier that outputs "real" or "fake". This is degenerate because:
- It destroys all intra-distribution structure
- The drifting field becomes essentially uniform (all generated points get the same direction)
- It does not provide useful local geometry for moving samples

### 8.3 Why the Self-Terms Don't Help

The self-p term $A = \mathbb{E}[k(y,y')]$ is **maximized** when all data points are close in feature space (i.e., $\phi$ collapses data). Similarly, self-q term $C$ is maximized when generated points are close. Since the $\phi$-objective is **maximization**, the self-terms actually **encourage** within-class collapse, not penalize it.

To penalize within-class collapse, we would need the self-terms to appear with the **opposite sign**. But $\operatorname{MMD}^2 = A - 2B + C$, where $A$ and $C$ have **positive** signs. Maximizing $\operatorname{MMD}^2$ means maximizing $A$ and $C$ while minimizing $B$. This is exactly the degenerate solution.

### 8.4 Comparison of Failure Modes

| Approach | $\max_\phi$ value | Failure mode |
|----------|-------------------|--------------|
| Witness $\Phi(x)$ | $\to +\infty$ (unbounded) | $\phi$ scales arbitrarily |
| Full $\operatorname{MMD}^2$ | $\leq 2$ (bounded) | $\phi$ becomes binary classifier |

The full $\operatorname{MMD}^2$ trades an **unbounded** failure for a **bounded but degenerate** failure. This is a genuine improvement for optimization stability (no gradient explosion), but does not solve the fundamental issue of $\phi$ learning a trivial discriminator.

### 8.5 Honest Verdict

**The direction partially succeeds and partially fails.**

**Successes:**
- The optimization is provably bounded ($\leq 2$), which is a real practical improvement.
- No normalization of $\phi$ outputs is needed for boundedness.
- Scaling $\phi$ uniformly does not help, removing one failure mode.

**Failures:**
- The optimal $\phi$ can still be degenerate (binary classifier).
- The self-terms encourage within-class collapse, not prevent it.
- The full $\operatorname{MMD}^2$ does not provide the "missing regularizer" we hoped for.

**Root cause of failure:** The $\operatorname{MMD}^2$ with a bounded kernel is inherently bounded, but its maximum corresponds to the kernel that best separates the two distributions --- which is a trivial solution when $\phi$ is unconstrained. The self-terms have the wrong sign to act as regularizers.

---

## 9. Training Algorithm (If Used Despite Limitations)

Despite the theoretical limitations, the bounded $\operatorname{MMD}^2$ objective may still be practically useful (bounded gradients, no normalization needed). Here is the pseudocode:

```
Algorithm: Drifting with Full Entropy-Regularized MMD²

Input: Generator f_θ, feature map φ_ψ, data distribution p, temperature τ
Hyperparameters: learning rates η_θ, η_ψ; batch sizes M, N; n_phi_iters

for step = 1, 2, ... do
    # Sample data and generated points
    {y_1, ..., y_M} ~ p_data
    ε_1, ..., ε_N ~ N(0, I)
    z_k = f_θ(ε_k) for k = 1, ..., N

    # --- φ update: maximize MMD²_τ(p, q; φ) ---
    for t = 1, ..., n_phi_iters do
        # Compute kernel matrix entries
        K_pp[j,j'] = exp(-||φ_ψ(y_j) - φ_ψ(y_{j'})||/τ)  for j ≠ j'
        K_pq[j,k]  = exp(-||φ_ψ(y_j) - φ_ψ(z_k)||/τ)
        K_qq[k,k'] = exp(-||φ_ψ(z_k) - φ_ψ(z_{k'})||/τ)  for k ≠ k'

        # Full MMD²
        A = mean(K_pp)       # self-p term
        B = mean(K_pq)       # cross term
        C = mean(K_qq)       # self-q term
        L_phi = A - 2*B + C

        # Gradient ascent on φ
        ψ ← ψ + η_ψ * ∇_ψ L_phi
    end

    # --- Drifting field (no grad, using updated φ) ---
    with no_grad:
        φ_x = φ_ψ(z_k.detach())  for each k
        φ_y = φ_ψ(y_j)           for each j
        φ_z = φ_ψ(z_k.detach())  for each k  (negative samples)

        # Softmax weights (same as before)
        w⁺_j(x) = softmax_τ(-||φ_x - φ_y_j||) for each x
        w⁻_k(x) = softmax_τ(-||φ_x - φ_z_k||) for each x

        # Drifting field
        V(x) = Σ_j w⁺_j · (y_j - x)/||y_j - x|| - Σ_k w⁻_k · (z_k - x)/||z_k - x||

        target = φ_ψ(z_k.detach()) + V   # target in φ-space

    # --- Generator update: minimize ||φ(f_θ(ε)) - target||² ---
    loss = mean_k ||φ_ψ(f_θ(ε_k)) - target_k||²
    θ ← θ - η_θ * ∇_θ loss

end
```

**Key differences from existing code:**
- The $\phi$-loss is now the full $\operatorname{MMD}^2$ (3 terms), not just $\|V\|^2$
- No L2-normalization of $\phi$ outputs needed (bounded by construction)
- The drifting field computation is unchanged

---

## 10. Equilibrium / Characterization Check

### 10.1 Does $\operatorname{MMD}^2_\tau(p, q; \phi) = 0$ for all $\phi$ Imply $p = q$?

**Proposition 2.** If $\operatorname{MMD}^2_\tau(p, q; \phi) = 0$ for all measurable $\phi: \mathcal{X} \to \mathbb{R}^d$ (for some $d$), then $p = q$.

**Proof sketch.** Take $\phi = \text{id}$ (the identity map). Then $k_\tau^{\text{id}}(x,y) = \exp(-\|x - y\|/\tau)$ is the standard Laplacian kernel with bandwidth $\tau$. The Laplacian kernel is **characteristic** (i.e., the kernel mean embedding is injective), which means:

$$\operatorname{MMD}^2(p, q; k_\tau^{\text{id}}) = 0 \implies p = q$$

This is a well-known result; see Sriperumbudur et al. (2010), "Hilbert space embeddings and metrics on probability measures." $\square$

**Remark.** The converse is immediate: $p = q$ implies $\operatorname{MMD}^2 = 0$ for all $\phi$, since $\operatorname{MMD}^2$ is always non-negative and equals zero when $p = q$.

### 10.2 Single $\phi$ Characterization

A more interesting question: for a **fixed** $\phi$, does $\operatorname{MMD}^2_\tau(p, q; \phi) = 0$ imply $p = q$?

In general, **no**. If $\phi$ is not injective, it can map different distributions to the same pushforward. For example, if $\phi$ is constant, then $\operatorname{MMD}^2 = 0$ for any $p, q$.

However, if $\phi$ is injective, then $k_\tau^\phi(x,y) = \exp(-\|\phi(x) - \phi(y)\|/\tau)$ is the Laplacian kernel on $\phi(\mathcal{X})$, and:

$$\operatorname{MMD}^2_\tau(p, q; \phi) = \operatorname{MMD}^2(\phi_\# p, \phi_\# q; k_\tau^{\text{id}}) = 0 \implies \phi_\# p = \phi_\# q$$

which implies $p = q$ if $\phi$ is injective.

### 10.3 Relevance to Training

In practice, we do not need $\operatorname{MMD}^2 = 0$ for all $\phi$; we only need that the $\phi$ found by maximization is discriminative enough to provide useful gradients. The characterization result confirms that the objective is sound: at equilibrium ($p = q$), the $\operatorname{MMD}^2$ is zero for all $\phi$, and the drifting field is zero.

---

## 11. Summary and Outlook

### 11.1 Summary Table

| Property | Witness $\Phi(x)$ | Full $\operatorname{MMD}^2$ |
|----------|-------------------|-----------|
| Boundedness over $\phi$ | No ($\to \tau \log N$) | Yes ($\leq 2$) |
| Collapse ($\phi = \text{const}$) | $\Phi = 0$ (min) | $\operatorname{MMD}^2 = 0$ (min) |
| Scaling ($\phi \to \alpha\phi$) | $\Phi$ unbounded | $\operatorname{MMD}^2 \to 0$ (min) |
| Binary classifier $\phi$ | Achieves $\tau \log N$ | Achieves $\approx 2$ |
| Drifting field | Attraction + repulsion | Same (unchanged) |
| Practical benefit | — | Bounded gradients, no norm needed |

### 11.2 What Would Actually Work

To prevent the binary-classifier solution, we need an objective where the **optimal $\phi$ preserves local structure**, not just separates $p$ from $q$. Some ideas:

1. **Constrain $\phi$ to be Lipschitz** (as in Wasserstein GANs): $\max_{\|\phi\|_{\text{Lip}} \leq 1} \operatorname{MMD}^2_\tau(p, q; \phi)$. The Lipschitz constraint prevents $\phi$ from mapping nearby points far apart, forcing it to preserve local geometry. Combined with the bounded $\operatorname{MMD}^2$, this would give a well-posed optimization.

2. **Use a different self-term sign**: Consider $-A + 2B - C + \lambda(A + C)$ to both maximize discrimination and penalize within-class collapse. But this is ad hoc and breaks the $\operatorname{MMD}^2$ interpretation.

3. **Regularize $\phi$ explicitly**: Add $-\lambda \cdot \operatorname{MMD}^2_\tau(p, p; \phi)$ as a regularizer, which penalizes $\phi$ that collapses data points. But this changes the objective.

4. **Use the $\operatorname{MMD}^2$ as a bounded replacement for $\|V\|^2$**: Instead of $\max_\phi \|V_\phi\|^2$ (unbounded), use $\max_\phi \operatorname{MMD}^2_\tau(p,q;\phi)$ (bounded). Even though the optimum is degenerate in theory, in practice with gradient-based optimization and finite neural networks, the optimizer may find useful non-degenerate features before reaching the degenerate maximum.

### 11.3 Final Assessment

**Direction 1 provides a bounded objective (real improvement) but does not solve the degeneracy problem (the optimal $\phi$ is still a binary classifier).** The self-terms in the $\operatorname{MMD}^2$ have the wrong sign to act as regularizers against within-class collapse. The key insight is that maximizing $\operatorname{MMD}^2$ over $\phi$ is equivalent to finding the best kernel for discriminating $p$ from $q$, and the best such kernel (without constraints on $\phi$) is trivially a Dirac-like kernel that clusters each class to a point.

The most promising follow-up is combining the bounded $\operatorname{MMD}^2$ with a **Lipschitz constraint** on $\phi$, which would prevent both unboundedness and degeneracy simultaneously.
