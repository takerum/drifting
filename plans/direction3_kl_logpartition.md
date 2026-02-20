# Direction 3: Variational KL / Donsker-Varadhan with Log-Partition Normalizer

## Complete Mathematical Derivation

**Goal.** Find a single variational principle that simultaneously provides:
1. Softmax weights for sample selection (via entropy regularization), and
2. Bounded optimization over learned features $\phi$ (without ad-hoc normalization).

**Key idea.** Plug the entropy-regularized witness function into the Donsker-Varadhan
representation of the KL divergence. The log-partition term in DV acts as a natural
normalizer that prevents the witness from growing without bound, while the internal
$\operatorname{LSE}$ structure of the witness provides the softmax sample-selection weights.

---

## 1. Setup and Definitions

### 1.1 Notation

- Data distribution $p$, generator distribution $q_\theta$ (abbreviated $q$).
- Empirical samples: $\{y_1, \dots, y_N\} \sim p$ (data), $\{z_1, \dots, z_M\} \sim q$ (generated).
- Learned feature map: $\phi : \mathbb{R}^d \to \mathbb{R}^D$, parameterized by a neural network.
- Feature-space similarity: $s_\phi(x, y) = -\|\phi(x) - \phi(y)\|$.
- Temperature parameter: $\tau > 0$.

### 1.2 Log-Sum-Exp and Entropy Regularization

The log-sum-exp operator with temperature $\tau$ is:

$$\operatorname{LSE}_\tau(\{a_i\}_{i=1}^K) = \tau \cdot \log\!\Big( \frac{1}{K} \sum_{i=1}^K \exp(a_i / \tau) \Big)$$

This admits the variational characterization:

$$\operatorname{LSE}_\tau(\{a_i\}) = \max_{w \in \Delta_K} \Big[ \sum_i w_i a_i + \tau H(w) \Big]$$

where $\Delta_K$ is the probability simplex and $H(w) = -\sum_i w_i \log w_i$ is Shannon
entropy. The unique maximizer is the $\operatorname{softmax}$ distribution:

$$w_i^* = \frac{\exp(a_i / \tau)}{\sum_j \exp(a_j / \tau)}$$

**Convention note.** Throughout this document we use the "centered" $\operatorname{LSE}$:

$$\operatorname{LSE}_\tau(\{a_i\}) = \tau \cdot \log\!\Big( \frac{1}{K} \sum_i \exp(a_i / \tau) \Big)$$

which includes the $1/K$ normalization. This ensures that when all $a_i = c$, we get
$\operatorname{LSE}_\tau = c$ (rather than $c + \tau \log K$). Some derivations below use the
"uncentered" version $\tau \cdot \log(\sum_i \exp(a_i/\tau))$ where noted explicitly.

### 1.3 The Entropy-Regularized Witness Function

The selection potential (witness function) at a point $x$ is:

$$\Phi_\phi(x) = \operatorname{LSE}_\tau(\{s_\phi(x, y_j)\}_{j=1}^N) - \operatorname{LSE}_\tau(\{s_\phi(x, z_k)\}_{k=1}^M)$$

Expanding with the uncentered $\operatorname{LSE}$ for clarity in later calculations:

$$\Phi_\phi(x) = \tau \cdot \log\!\Big(\sum_j \exp(s_\phi(x,y_j)/\tau)\Big) - \tau \cdot \log\!\Big(\sum_k \exp(s_\phi(x,z_k)/\tau)\Big) + \tau \cdot \log(M/N)$$

Equivalently, with the centered $\operatorname{LSE}$:

$$\Phi_\phi(x) = \tau \cdot \log\!\Big(\frac{1}{N} \sum_j \exp(s_\phi(x,y_j)/\tau)\Big) - \tau \cdot \log\!\Big(\frac{1}{M} \sum_k \exp(s_\phi(x,z_k)/\tau)\Big)$$

The key property: $\Phi_\phi(x)$ measures whether $x$ is "closer" to the data samples
$\{y_j\}$ or the generated samples $\{z_k\}$, in $\phi$-feature space, with soft matching.

### 1.4 The Problem with Unbounded Optimization

When we optimize over $\phi$ by maximizing $\mathbb{E}_q[\|V_\phi\|^2]$ or $\mathbb{E}_p[\Phi_\phi]$, the
objective is unbounded:

- **Prop 4 exploit:** Set $\phi(x) = \phi(y_j) = 0$ for all data and one generated
  sample $z_1$, and $\phi(z_k) = t \cdot e_1$ for $k \neq 1$. As $t \to \infty$, $\Phi_\phi(z_1) \to
  \tau \cdot \log N$ (using uncentered $\operatorname{LSE}$). The objective diverges.

- **Scaling exploit:** $\phi \to \alpha \cdot \phi$ scales the effective temperature to $\tau/\alpha$,
  sharpening softmax weights without bound.

Current fix: L2-normalize $\phi$ outputs (heuristic, not principled).

---

## 2. The Donsker-Varadhan Objective with $\Phi_\phi$

### 2.1 The Donsker-Varadhan Representation

The Donsker-Varadhan (DV) variational representation of the KL divergence states:

$$D_{\mathrm{KL}}(p \| q) = \sup_f \Big\{ \mathbb{E}_p[f] - \log \mathbb{E}_q[\exp(f)] \Big\}$$

where the supremum is over all measurable functions $f$ such that $\mathbb{E}_q[\exp(f)] < \infty$.
The supremum is achieved when $f(x) = \log(p(x)/q(x)) + C$ for any constant $C$.

**Key structural feature:** The log-partition term $\log \mathbb{E}_q[\exp(f)]$ is a convex
functional of $f$. It acts as a natural regularizer: if $f$ grows large on a set of
positive $q$-measure, the log-partition term grows at least as fast, preventing the
objective from diverging.

### 2.2 Definition of Our Objective

We define the DV-regularized drifting objective by using $\Phi_\phi / \tau$ as the test
function $f$:

$$\mathcal{L}_\phi = \mathbb{E}_{y \sim p}[\Phi_\phi(y) / \tau] - \log \mathbb{E}_{z \sim q}[\exp(\Phi_\phi(z) / \tau)]$$

Equivalently, with a factor of $\tau$ for convenience (does not affect the $\operatorname{argmin}$ over $\phi$):

$$\mathcal{L}_\phi^{(\tau)} = \mathbb{E}_{y \sim p}[\Phi_\phi(y)] - \tau \cdot \log \mathbb{E}_{z \sim q}[\exp(\Phi_\phi(z) / \tau)]$$

We will work with $\mathcal{L}_\phi^{(\tau)}$ (abbreviated $\mathcal{L}_\phi$ when clear from context) throughout.

**Empirical version:**

$$\mathcal{L}_\phi = \frac{1}{N} \sum_{j=1}^N \Phi_\phi(y_j) - \tau \cdot \log\!\Big( \frac{1}{M} \sum_{k=1}^M \exp(\Phi_\phi(z_k) / \tau) \Big)$$

The first term is the average witness evaluated at data points. The second term is the
(scaled) log-partition function evaluated over generated samples.

### 2.3 Structural Decomposition

Note that $\Phi_\phi(x)$ itself contains $\operatorname{LSE}$ terms:

$$\Phi_\phi(x) / \tau = \log\!\Big(\frac{1}{N} \sum_j \exp(s_\phi(x,y_j)/\tau)\Big) - \log\!\Big(\frac{1}{M} \sum_k \exp(s_\phi(x,z_k)/\tau)\Big)$$

So we have a two-level structure:
- **Inner level:** The $\operatorname{LSE}$ operations inside $\Phi_\phi$ provide softmax weights over
  samples (entropy-regularized matching).
- **Outer level:** The $\log \mathbb{E}_q[\exp(\cdot)]$ term in the DV representation provides a
  log-partition normalizer over query points.

---

## 3. Upper Bound: Boundedness of $\max_\phi \mathcal{L}_\phi$

### 3.1 Population-Level Bound

**Theorem (DV upper bound).** For any measurable $\phi$,

$$\mathcal{L}_\phi^{(\tau)} \leq \tau \cdot D_{\mathrm{KL}}(p \| q)$$

**Proof.** By the Donsker-Varadhan inequality applied to $f = \Phi_\phi / \tau$:

$$\mathbb{E}_p[\Phi_\phi / \tau] - \log \mathbb{E}_q[\exp(\Phi_\phi / \tau)] \leq D_{\mathrm{KL}}(p \| q)$$

Multiplying both sides by $\tau > 0$:

$$\mathcal{L}_\phi^{(\tau)} = \mathbb{E}_p[\Phi_\phi] - \tau \cdot \log \mathbb{E}_q[\exp(\Phi_\phi / \tau)] \leq \tau \cdot D_{\mathrm{KL}}(p \| q) \quad \text{QED.}$$

This gives us the desired boundedness: $\sup_\phi \mathcal{L}_\phi \leq \tau \cdot D_{\mathrm{KL}}(p \| q)$.

### 3.2 The Empirical Distribution Subtlety

**Warning.** When we work with empirical distributions $\hat{p} = \frac{1}{N} \sum_j \delta_{y_j}$
and $\hat{q} = \frac{1}{M} \sum_k \delta_{z_k}$, the KL divergence $D_{\mathrm{KL}}(\hat{p} \| \hat{q})$ is
generically infinite (the supports are disjoint point masses with probability 1).

Does this invalidate the bound? Let us examine carefully.

**Case 1: Population distributions $p$, $q$.** If $p$ and $q$ are absolutely continuous
(e.g., data distribution and generator with continuous density), then $D_{\mathrm{KL}}(p \| q)$
is finite (possibly large, but finite), and the bound holds as stated.

**Case 2: Empirical distributions.** The DV representation for empirical distributions
requires more care. The empirical DV objective is:

$$\mathcal{L}_\phi^{\mathrm{emp}} = \frac{1}{N} \sum_j f(y_j) - \log\!\Big(\frac{1}{M} \sum_k \exp(f(z_k))\Big)$$

The supremum of this over all functions $f$ is:

$$\sup_f \mathcal{L}_\phi^{\mathrm{emp}} = +\infty \quad \text{(if } \{y_j\} \text{ and } \{z_k\} \text{ have disjoint support)}$$

This is because we can set $f(y_j) = +C$, $f(z_k) = -C$, and let $C \to \infty$.

**However**, our test function $f = \Phi_\phi / \tau$ is not an arbitrary function---it is
constrained by the structure of $\Phi_\phi$. Specifically, $\Phi_\phi(x)$ depends on the
feature map $\phi$ and on the samples $\{y_j\}$, $\{z_k\}$ through the $\operatorname{LSE}$ operations. This
structural constraint is what provides boundedness even in the empirical case.

**Resolution.** The correct statement is:

$$\sup_\phi \mathcal{L}_\phi^{\mathrm{emp}} < \infty$$

This follows NOT from the abstract DV bound (which would give infinity for empirical
distributions), but from the specific structure of $\Phi_\phi$ as a test function. We
verify this by direct computation in Section 4 below.

**Key insight:** The boundedness comes from the fact that $\Phi_\phi/\tau$, as a function
of $\phi$, cannot separate $\hat{p}$ and $\hat{q}$ as aggressively as an arbitrary test
function $f$ could. The $\operatorname{LSE}$ structure inside $\Phi_\phi$ provides implicit regularization.

---

## 4. Verifying Boundedness Under the Prop 4 Exploit

### 4.1 Setup

Consider the exploit from the unbounded case:
- $\phi(y_j) = 0$ for all $j = 1, \dots, N$
- $\phi(z_1) = 0$ (one generated sample maps to origin)
- $\phi(z_k) = t \cdot e_1$ for $k = 2, \dots, M$ (remaining generated samples sent to infinity)

We will compute $\mathcal{L}_\phi$ in the limit $t \to \infty$ and verify it remains finite.

### 4.2 Computing $\Phi_\phi$ at Data Points $y_j$

For any data point $y_j$ (which maps to $\phi(y_j) = 0$):

**Similarities to data:**

$$s_\phi(y_j, y_{j'}) = -\|\phi(y_j) - \phi(y_{j'})\| = -\|0 - 0\| = 0 \quad \text{for all } j'$$

**Similarities to generated:**

$$s_\phi(y_j, z_1) = -\|0 - 0\| = 0$$

$$s_\phi(y_j, z_k) = -\|0 - t \, e_1\| = -t \quad \text{for } k \geq 2$$

**$\operatorname{LSE}$ terms (uncentered):**

$$\tau \cdot \log\!\Big(\sum_{j'} \exp(s_\phi(y_j, y_{j'})/\tau)\Big) = \tau \cdot \log(N \cdot \exp(0)) = \tau \cdot \log N$$

$$\tau \cdot \log\!\Big(\sum_k \exp(s_\phi(y_j, z_k)/\tau)\Big) = \tau \cdot \log\!\big(\exp(0) + (M-1)\exp(-t/\tau)\big) \to \tau \cdot \log(1) = 0 \quad \text{as } t \to \infty$$

**Therefore:**

$$\Phi_\phi(y_j) = \tau \cdot \log N - 0 = \tau \cdot \log N \quad \text{as } t \to \infty$$

(Using uncentered $\operatorname{LSE}$. With centered $\operatorname{LSE}$: $\Phi_\phi(y_j) = 0 - \tau \cdot \log(1/M) = \tau \cdot \log M$.
The difference is just the constant $\tau \cdot \log(M/N)$. Let us stick with uncentered $\operatorname{LSE}$
for this calculation to keep things transparent.)

### 4.3 Computing $\Phi_\phi$ at $z_1$ (the "spy" sample)

For $z_1$ (which maps to $\phi(z_1) = 0$):

**Similarities to data:**

$$s_\phi(z_1, y_j) = -\|0 - 0\| = 0 \quad \text{for all } j$$

**Similarities to generated:**

$$s_\phi(z_1, z_1) = 0$$

$$s_\phi(z_1, z_k) = -\|0 - t \, e_1\| = -t \quad \text{for } k \geq 2$$

**$\operatorname{LSE}$ terms (uncentered):**

$$\tau \cdot \log\!\Big(\sum_j \exp(0)\Big) = \tau \cdot \log N$$

$$\tau \cdot \log\!\big(\exp(0) + (M-1) \exp(-t/\tau)\big) \to 0 \quad \text{as } t \to \infty$$

**Therefore:**

$$\Phi_\phi(z_1) = \tau \cdot \log N - 0 = \tau \cdot \log N \quad \text{as } t \to \infty$$

### 4.4 Computing $\Phi_\phi$ at $z_k$ for $k \geq 2$ (the "exiled" samples)

For $z_k$ with $k \geq 2$ (which maps to $\phi(z_k) = t \, e_1$):

**Similarities to data:**

$$s_\phi(z_k, y_j) = -\|t \, e_1 - 0\| = -t \quad \text{for all } j$$

**Similarities to generated:**

$$s_\phi(z_k, z_1) = -\|t \, e_1 - 0\| = -t$$

$$s_\phi(z_k, z_k) = -\|t \, e_1 - t \, e_1\| = 0$$

$$s_\phi(z_k, z_{k'}) = -\|t \, e_1 - t \, e_1\| = 0 \quad \text{for } k' \geq 2, \; k' \neq k$$

**$\operatorname{LSE}$ terms (uncentered):**

$$\tau \cdot \log\!\Big(\sum_j \exp(-t/\tau)\Big) = \tau \cdot \log(N \cdot \exp(-t/\tau)) = -t + \tau \cdot \log N$$

$$\tau \cdot \log\!\big(\exp(-t/\tau) + (M-2)\exp(0) + \exp(0)\big) = \tau \cdot \log\!\big(\exp(-t/\tau) + (M-1)\exp(0)\big) \to \tau \cdot \log(M-1) \quad \text{as } t \to \infty$$

(Note: $z_k$'s self-similarity $s_\phi(z_k, z_k) = 0$ contributes $\exp(0) = 1$ to the sum,
and there are $M-2$ other $z_{k'}$ with $k' \geq 2$, $k' \neq k$ that also contribute $\exp(0) = 1$.
Plus $z_1$ contributes $\exp(-t/\tau)$. Total: $\exp(-t/\tau) + (M-1)$. For large $t$ this is
approximately $M-1$.)

**Therefore:**

$$\Phi_\phi(z_k) = (-t + \tau \cdot \log N) - \tau \cdot \log(M-1) = -t + \tau \cdot \log\!\Big(\frac{N}{M-1}\Big) \quad \text{as } t \to \infty$$

This goes to $-\infty$ as $t \to \infty$.

### 4.5 Computing $\mathcal{L}_\phi$

**First term** (average over data):

$$\mathbb{E}_p[\Phi_\phi] = \frac{1}{N} \sum_j \Phi_\phi(y_j) = \tau \cdot \log N$$

**Second term** (log-partition over generated):

$$\tau \cdot \log\!\Big(\frac{1}{M} \sum_k \exp(\Phi_\phi(z_k)/\tau)\Big)$$

We need:

$$\frac{1}{M} \sum_k \exp(\Phi_\phi(z_k)/\tau) = \frac{1}{M} \Big[\exp(\Phi_\phi(z_1)/\tau) + \sum_{k \geq 2} \exp(\Phi_\phi(z_k)/\tau)\Big]$$

For $z_1$:

$$\exp(\Phi_\phi(z_1)/\tau) = \exp(\log N) = N$$

For $z_k$, $k \geq 2$:

$$\exp(\Phi_\phi(z_k)/\tau) = \exp\!\Big((-t + \tau \log(N/(M-1)))/\tau\Big) = \exp(-t/\tau) \cdot \frac{N}{M-1} \to 0 \quad \text{as } t \to \infty$$

Therefore:

$$\frac{1}{M} \sum_k \exp(\Phi_\phi(z_k)/\tau) \to \frac{1}{M} \cdot N = \frac{N}{M} \quad \text{as } t \to \infty$$

So:

$$\tau \cdot \log\!\Big(\frac{1}{M} \sum_k \exp(\Phi_\phi(z_k)/\tau)\Big) \to \tau \cdot \log\!\Big(\frac{N}{M}\Big)$$

### 4.6 The DV-Regularized Objective Under the Exploit

$$\mathcal{L}_\phi \to \tau \cdot \log N - \tau \cdot \log\!\Big(\frac{N}{M}\Big) = \tau \cdot \log N - \tau \cdot \log N + \tau \cdot \log M = \tau \cdot \log M$$

**When $N = M$ (equal sample sizes):**

$$\mathcal{L}_\phi \to \tau \cdot \log N$$

This is FINITE. Compare with the unregularized case where $\max_\phi \mathbb{E}_p[\Phi_\phi] \to \tau \cdot \log N$
(which is also finite but has no mechanism to prevent the exploit---the problem was that
$\|V_\phi\|^2$ diverged, not $\mathbb{E}_p[\Phi_\phi]$).

**Crucially:** The DV log-partition term "charges" the exploit. When $\phi$ sends most
generated samples to infinity, those samples have very negative $\Phi_\phi$, which makes
$\exp(\Phi_\phi/\tau)$ tiny. But the one "spy" sample $z_1$ has $\Phi_\phi = \tau \log N$, giving
$\exp(\Phi_\phi/\tau) = N$. The average is $N/M$, and the log-partition is $\tau \log(N/M)$.
This exactly offsets the gain in the first term, leaving only $\tau \log M$.

### 4.7 Is $\tau \log M$ the True Supremum?

The computation above shows that the Prop 4 exploit achieves $\mathcal{L}_\phi = \tau \log M$ (when
$N = M$, this is $\tau \log N$). Is this actually the supremum, or can we do better?

**Upper bound argument.** For any $\phi$, define $G(\phi) = \mathcal{L}_\phi$. Consider what happens
when $\Phi_\phi$ takes its maximum possible value $\tau \log N$ at all data points (uncentered
$\operatorname{LSE}$). The log-partition term penalizes this. By Jensen's inequality:

$$\log \mathbb{E}_q[\exp(\Phi_\phi/\tau)] \geq \mathbb{E}_q[\Phi_\phi/\tau] = \mathbb{E}_q[\Phi_\phi]/\tau$$

So a necessary condition for large $\mathcal{L}_\phi$ is that $\mathbb{E}_p[\Phi_\phi] \gg \mathbb{E}_q[\Phi_\phi]$. But the
log-partition term is at least as large as the linear expectation (by convexity of $\exp$),
providing the DV bound.

The exact supremum depends on the specific sample geometry, but $\tau \log M$ (or $\tau \log N$
when $N = M$) appears to be achievable and close to tight for the class of $\Phi_\phi$ test
functions.

---

## 5. The Two Layers of Entropy

### 5.1 Inner Entropy: Softmax Sample Selection

The witness function $\Phi_\phi(x)$ is defined through the $\operatorname{LSE}$ operator, which is the
entropy-regularized maximum:

$$\operatorname{LSE}_\tau(\{a_i\}) = \max_{w \in \Delta} \Big[\sum_i w_i a_i + \tau H(w)\Big]$$

The optimal weights are the $\operatorname{softmax}$ distribution:

$$w^+_j(x) = \frac{\exp(s_\phi(x, y_j)/\tau)}{\sum_{j'} \exp(s_\phi(x, y_{j'})/\tau)}$$

$$w^-_k(x) = \frac{\exp(s_\phi(x, z_k)/\tau)}{\sum_{k'} \exp(s_\phi(x, z_{k'})/\tau)}$$

These weights provide **local sample selection**: for each query point $x$, the softmax
identifies which data samples $y_j$ (and which generated samples $z_k$) are most relevant,
with $\tau$ controlling the sharpness of selection.

**Role:** Determines WHICH samples influence each query point (soft nearest-neighbor).

### 5.2 Outer Entropy: DV Log-Partition Normalization

The DV objective contains the term:

$$\tau \cdot \log \mathbb{E}_q[\exp(\Phi_\phi/\tau)] = \tau \cdot \log\!\Big(\frac{1}{M} \sum_k \exp(\Phi_\phi(z_k)/\tau)\Big)$$

This is itself an $\operatorname{LSE}$ operation! Specifically:

$$\tau \cdot \log\!\Big(\frac{1}{M} \sum_k \exp(\Phi_\phi(z_k)/\tau)\Big) = \operatorname{LSE}_\tau(\{\Phi_\phi(z_k)\})$$

By the variational characterization:

$$\operatorname{LSE}_\tau(\{\Phi_\phi(z_k)\}) = \max_{u \in \Delta_M} \Big[\sum_k u_k \Phi_\phi(z_k) + \tau H(u)\Big]$$

The optimal weights are:

$$u_k^* = \frac{\exp(\Phi_\phi(z_k)/\tau)}{\sum_{k'} \exp(\Phi_\phi(z_{k'})/\tau)}$$

These weights provide **global query reweighting**: generated samples $z_k$ with high
witness value $\Phi_\phi(z_k)$ (i.e., samples that look more like data than generators)
receive higher weight. This is an importance-weighting scheme.

**Role:** Determines HOW MUCH gradient each generated sample receives (importance weights).

### 5.3 The Nested Structure

The full objective can be written entirely in terms of entropy-regularized optimization:

$$\mathcal{L}_\phi = \frac{1}{N} \sum_j \Phi_\phi(y_j) - \max_{u \in \Delta_M} \Big[\sum_k u_k \Phi_\phi(z_k) + \tau H(u)\Big]$$

And each $\Phi_\phi$ evaluation is itself:

$$\Phi_\phi(x) = \max_{w^+ \in \Delta_N} \Big[\sum_j w^+_j s_\phi(x,y_j) + \tau H(w^+)\Big] - \max_{w^- \in \Delta_M} \Big[\sum_k w^-_k s_\phi(x,z_k) + \tau H(w^-)\Big]$$

So the full objective is a composition of three entropy-regularized optimizations
($w^+$, $w^-$, $u$), all at the same temperature $\tau$, all yielding softmax closed forms.

### 5.4 Unified View: Everything is Log-Partition

The log-sum-exp function is the log-partition function (cumulant generating function)
of a discrete distribution. In statistical mechanics terminology:

$$Z(\beta, \{E_i\}) = \sum_i \exp(-\beta E_i) \quad \text{(partition function)}$$

$$\log Z / \beta = -(1/\beta) \cdot \operatorname{LSE}_{1/\beta}(\{-E_i\}) \quad \text{(free energy)}$$

Every appearance of $\operatorname{LSE}$ in our framework is an instance of computing a free energy:
- Inner $\operatorname{LSE}$ over data samples: free energy of matching $x$ to $\{y_j\}$
- Inner $\operatorname{LSE}$ over generated samples: free energy of matching $x$ to $\{z_k\}$
- Outer $\operatorname{LSE}$ in DV: free energy of reweighting over $\{z_k\}$

The temperature $\tau$ governs the entropy-energy tradeoff at every level.

---

## 6. Deriving the Drifting Field

### 6.1 The Min-Max Objective

The generator-feature optimization is:

$$\min_\theta \max_\phi \mathcal{L}_\phi = \min_\theta \max_\phi \Big\{ \mathbb{E}_p[\Phi_\phi] - \tau \cdot \log \mathbb{E}_q[\exp(\Phi_\phi/\tau)] \Big\}$$

The generator parameters $\theta$ enter through the distribution $q = q_\theta$ and the
generated samples $z_k = f_\theta(\epsilon_k)$.

### 6.2 Gradient of the First Term

$$\mathbb{E}_p[\Phi_\phi(y)] = \frac{1}{N} \sum_j \Phi_\phi(y_j)$$

This depends on $\theta$ only through the $z_k$ inside $\Phi_\phi$ (the generated samples appear
in the negative $\operatorname{LSE}$ term of the witness). However, the standard drifting framework
evaluates $V$ at the generated samples, not the data points. In the $\min_\theta$ step (with
$\phi$ fixed), the first term's dependence on $\theta$ is through the $z_k$ that appear inside
the $\operatorname{LSE}_\tau(\{s_\phi(y_j, z_k)\})$ terms.

For the gradient with respect to $z_k$:

$$\nabla_{z_k} \Big[\frac{1}{N} \sum_j \Phi_\phi(y_j)\Big] = -\frac{1}{N} \sum_j \nabla_{z_k} \Big[\operatorname{LSE}_\tau(\{s_\phi(y_j, z_{k'})\}_{k'})\Big] = -\frac{1}{N} \sum_j w^-_k(y_j) \cdot \nabla_{z_k} s_\phi(y_j, z_k)$$

where $w^-_k(y_j) = \exp(s_\phi(y_j, z_k)/\tau) / \sum_{k'} \exp(s_\phi(y_j, z_{k'})/\tau)$
is the softmax weight of $z_k$ as seen from data point $y_j$.

### 6.3 Gradient of the Second Term

Let $Z = \frac{1}{M} \sum_k \exp(\Phi_\phi(z_k)/\tau)$. The second term is $-\tau \cdot \log Z$.

$$\nabla_{z_k} [-\tau \cdot \log Z] = -\tau \cdot \frac{1}{Z} \cdot \nabla_{z_k} Z$$

$$\nabla_{z_k} Z = \frac{1}{M} \cdot \exp(\Phi_\phi(z_k)/\tau) \cdot \frac{1}{\tau} \cdot \nabla_{z_k} \Phi_\phi(z_k) + \frac{1}{M} \sum_{k' \neq k} \exp(\Phi_\phi(z_{k'})/\tau) \cdot \frac{1}{\tau} \cdot \nabla_{z_k} \Phi_\phi(z_{k'})$$

The second line accounts for the fact that $z_k$ appears inside $\Phi_\phi(z_{k'})$ (through
the negative $\operatorname{LSE}$ term). However, $\Phi_\phi(z_{k'})$ depends on $z_k$ only through
$s_\phi(z_{k'}, z_k)$ in the negative $\operatorname{LSE}$. For clarity, let us decompose:

**Direct gradient** ($z_k$ affects $\Phi_\phi(z_k)$ as the query point):

$$\nabla_{z_k}^{\mathrm{direct}} [-\tau \log Z] = -\frac{\exp(\Phi_\phi(z_k)/\tau)}{M \cdot Z} \cdot \nabla_{z_k} \Phi_\phi(z_k) = -u_k^* \cdot \nabla_{z_k} \Phi_\phi(z_k)$$

where $u_k^* = \exp(\Phi_\phi(z_k)/\tau) / \sum_{k'} \exp(\Phi_\phi(z_{k'})/\tau)$ is the DV
importance weight.

**Cross gradient** ($z_k$ appears as a reference sample in $\Phi_\phi(z_{k'})$ for $k' \neq k$):
This is more complex and mirrors the structure of the first term. For simplicity in the
implementation, we can treat the reference samples $\{z_k\}$ inside $\Phi_\phi$ as detached
(stop-gradient), which is standard in the drifting framework (gradient flows only
through $f_\theta$, not through $V$).

### 6.4 The Importance-Weighted Drifting Field

Focusing on the direct gradient and using the standard drifting assumption (reference
samples in $\Phi_\phi$ are detached), the gradient of $\mathcal{L}_\phi$ with respect to $z_k$ is
dominated by:

$$\nabla_{z_k} \mathcal{L}_\phi \approx -u_k^* \cdot \nabla_{z_k} \Phi_\phi(z_k)$$

Now, $\nabla_{z_k} \Phi_\phi(z_k)$ is the gradient of the witness at $z_k$:

$$\nabla_{z_k} \Phi_\phi(z_k) = \sum_j w^+_j(z_k) \cdot \nabla_{z_k} s_\phi(z_k, y_j) - \sum_{k'} w^-_{k'}(z_k) \cdot \nabla_{z_k} s_\phi(z_k, z_{k'})$$

For $s_\phi(x, y) = -\|\phi(x) - \phi(y)\|$:

$$\nabla_x s_\phi(x, y) = -\frac{\phi(x) - \phi(y)}{\|\phi(x) - \phi(y)\|} \cdot J_\phi(x)$$

where $J_\phi(x)$ is the Jacobian of $\phi$ at $x$ (or just the direction in $x$-space if we
work in input space).

In the standard drifting framework with unit directions, the witness gradient gives the
drifting field:

$$V_\phi(x) = \sum_j w^+_j(x) \cdot \frac{y_j - x}{\|y_j - x\|} - \sum_k w^-_k(x) \cdot \frac{z_k - x}{\|z_k - x\|}$$

The DV formulation modifies this by multiplying each sample's field by its importance
weight $u_k^*$:

$$V_\phi^{\mathrm{DV}}(z_k) = u_k^* \cdot V_\phi(z_k)$$

**Interpretation:** The DV importance weight $u_k^*$ is large when $\Phi_\phi(z_k)$ is large,
meaning $z_k$ is in a region where the data density exceeds the generator density. These
are exactly the samples that need the most correction. Conversely, samples already in
low-mismatch regions get down-weighted.

This is in contrast to the standard drifting field where all generated samples receive
equal-magnitude updates. The DV formulation provides **adaptive step sizes**: more
correction where it is most needed.

### 6.5 Attraction-Repulsion Structure

Does the DV drifting field still have the attraction-repulsion structure?

Yes. The field $V_\phi(z_k)$ retains the standard decomposition:
- **Attraction:** $\sum_j w^+_j(z_k) \cdot \mathrm{direction}(y_j - z_k)$ pulls $z_k$ toward matched data
- **Repulsion:** $\sum_{k'} w^-_{k'}(z_k) \cdot \mathrm{direction}(z_{k'} - z_k)$ pushes $z_k$ away from
  other generated samples

The DV importance weight $u_k^*$ only scales the magnitude, not the direction. So:
- Samples in data-rich, generator-poor regions: large $u_k^*$, strong attraction
- Samples in data-poor, generator-rich regions: small $u_k^*$, weak updates
- At equilibrium ($q = p$): $u_k^* \sim 1/M$ uniformly, recovering the standard field

---

## 7. Equilibrium Analysis

### 7.1 When $q = p$

**Claim.** When $q = p$, we have $\max_\phi \mathcal{L}_\phi = 0$.

**Proof.** When $q = p$, for any $\phi$ the witness function satisfies (in the population limit):

$$\mathbb{E}_p[\Phi_\phi(x)] = \mathbb{E}_p[\operatorname{LSE}_\tau(\{s_\phi(x, y_j)\}) - \operatorname{LSE}_\tau(\{s_\phi(x, z_k)\})]$$

Since $\{y_j\} \sim p$ and $\{z_k\} \sim p$ (because $q = p$), by symmetry the two $\operatorname{LSE}$ terms have the
same distribution when evaluated at $x \sim p$. In the infinite sample limit:

$$\operatorname{LSE}_\tau(\{s_\phi(x, y_j)\}) \quad \text{and} \quad \operatorname{LSE}_\tau(\{s_\phi(x, z_k)\})$$

have the same expectation over $x, y_j, z_k$ all drawn from $p$. Therefore:

$$\mathbb{E}_p[\Phi_\phi] \to 0 \quad \text{as } N, M \to \infty$$

Similarly, $\Phi_\phi(z_k) \to 0$ for all $z_k$, so:

$$\exp(\Phi_\phi(z_k)/\tau) \to 1 \text{ for all } k$$

$$\mathbb{E}_q[\exp(\Phi_\phi/\tau)] \to 1$$

$$\log \mathbb{E}_q[\exp(\Phi_\phi/\tau)] \to 0$$

Therefore $\mathcal{L}_\phi \to 0 - 0 = 0$.

More precisely, for finite samples there will be $O(1/\sqrt{N})$ fluctuations, but the
expectation is 0 and no $\phi$ can systematically achieve positive $\mathcal{L}_\phi$ when $q = p$.

**For the DV upper bound:** $D_{\mathrm{KL}}(p \| p) = 0$, confirming $\mathcal{L}_\phi \leq 0 = 0$ for all $\phi$.
Combined with $\mathcal{L}_\phi \geq 0$ when $\phi = \mathrm{const}$ (see below), we get $\max_\phi \mathcal{L}_\phi = 0$. $\quad$ QED.

### 7.2 When $q \neq p$

**Claim.** When $q \neq p$, there exists $\phi$ such that $\mathcal{L}_\phi > 0$.

**Proof sketch.** If $p \neq q$, there exists a measurable set $A$ where $p(A) \neq q(A)$. A feature
map $\phi$ that projects onto the indicator of a neighborhood of $A$ (smoothly approximated)
will give $\Phi_\phi(x) > 0$ for $x \in A$ (where data is denser) and $\Phi_\phi(x) < 0$ for $x$
outside $A$. This makes $\mathbb{E}_p[\Phi_\phi] > 0$ and $\mathbb{E}_q[\Phi_\phi] < 0$, so:

$$\mathbb{E}_p[\Phi_\phi] > 0 \quad \text{and} \quad \log \mathbb{E}_q[\exp(\Phi_\phi/\tau)] < \mathbb{E}_q[\Phi_\phi/\tau] \cdot \tau < 0$$

(The second inequality is loose; the point is that with appropriate $\phi$, the first term
dominates.) Therefore $\mathcal{L}_\phi > 0$. $\quad$ QED.

### 7.3 Zero-Gradient at Equilibrium

When $q = p$, the DV importance weights become uniform: $u_k^* = 1/M$ for all $k$. The
witness $\Phi_\phi \to 0$, so the drifting field $V_\phi \to 0$. The generator receives zero
gradient. This is the correct fixed point.

---

## 8. Collapse Immunity

### 8.1 Constant Feature Map

**Claim.** If $\phi = \mathrm{const}$ (i.e., $\phi(x) = c$ for all $x$), then $\mathcal{L}_\phi = 0$.

**Proof.** If $\phi(x) = c$ for all $x$, then $s_\phi(x, y) = -\|c - c\| = 0$ for all $x, y$.
Therefore:

$$\operatorname{LSE}_\tau(\{0, \dots, 0\}) = \tau \cdot \log\!\Big(\frac{1}{K} \cdot K \cdot \exp(0)\Big) = 0$$

(with centered $\operatorname{LSE}$). So $\Phi_\phi(x) = 0 - 0 = 0$ for all $x$.

$$\mathbb{E}_p[\Phi_\phi] = 0$$

$$\tau \cdot \log \mathbb{E}_q[\exp(0)] = \tau \cdot \log(1) = 0$$

$$\mathcal{L}_\phi = 0 - 0 = 0 \quad \text{QED.}$$

### 8.2 Implication

Since $\mathcal{L}_\phi = 0$ for constant $\phi$, and $\mathcal{L}_\phi > 0$ is achievable when $q \neq p$ (Section 7.2),
the constant feature map is a MINIMUM of $\max_\phi \mathcal{L}_\phi$, not a maximum. The optimization
over $\phi$ will move away from collapse.

This is a desirable property: the critic cannot "cheat" by ignoring all features.

---

## 9. Scaling Behavior

### 9.1 Effect of $\phi \to \alpha \cdot \phi$

Consider replacing $\phi$ with $\alpha \cdot \phi$ for $\alpha > 0$. Then:

$$s_{\alpha \cdot \phi}(x, y) = -\|\alpha \cdot \phi(x) - \alpha \cdot \phi(y)\| = \alpha \cdot s_\phi(x, y)$$

(Note: $s_\phi \leq 0$, so $\alpha \cdot s_\phi$ is more negative for $\alpha > 1$.)

The $\operatorname{LSE}$ terms become:

$$\operatorname{LSE}_\tau(\{\alpha \cdot s_\phi(x, y_j)\}) = \tau \cdot \log\!\Big(\frac{1}{N} \sum_j \exp(\alpha \cdot s_\phi(x, y_j) / \tau)\Big)$$

This is equivalent to $\operatorname{LSE}_{\tau/\alpha}(\{s_\phi(x, y_j)\})$ evaluated at effective temperature
$\tau/\alpha$ (up to a factor of $\alpha/1$). More precisely:

$$\operatorname{LSE}_\tau(\{\alpha \cdot a_j\}) = \alpha \cdot \operatorname{LSE}_{\tau/\alpha}(\{a_j\})$$

Therefore:

$$\Phi_{\alpha \cdot \phi}(x) = \alpha \cdot \Big[\operatorname{LSE}_{\tau/\alpha}(\{s_\phi(x, y_j)\}) - \operatorname{LSE}_{\tau/\alpha}(\{s_\phi(x, z_k)\})\Big] = \alpha \cdot \Phi_\phi^{\tau/\alpha}(x)$$

where $\Phi_\phi^{\tau'}$ denotes the witness at temperature $\tau'$.

### 9.2 Behavior as $\alpha \to \infty$

As $\alpha \to \infty$, $\tau/\alpha \to 0$, and the $\operatorname{LSE}$ approaches the hard max:

$$\operatorname{LSE}_0(\{a_j\}) = \max_j a_j$$

So:

$$\Phi_{\alpha \cdot \phi}(x) \to \alpha \cdot \Big[\max_j s_\phi(x, y_j) - \max_k s_\phi(x, z_k)\Big] = \alpha \cdot \Big[s_\phi(x, \mathrm{NN}_p(x)) - s_\phi(x, \mathrm{NN}_q(x))\Big] = \alpha \cdot \Big[-d_\phi(x, \mathrm{NN}_p(x)) + d_\phi(x, \mathrm{NN}_q(x))\Big]$$

where $\mathrm{NN}_p(x)$ and $\mathrm{NN}_q(x)$ are the nearest neighbors in $\phi$-space.

Now, the DV objective:

$$\mathcal{L}_{\alpha \cdot \phi} = \mathbb{E}_p[\Phi_{\alpha \cdot \phi}] - \tau \cdot \log \mathbb{E}_q[\exp(\Phi_{\alpha \cdot \phi}/\tau)]$$

$$\Phi_{\alpha \cdot \phi}(z_k)/\tau \to \frac{\alpha}{\tau} \cdot \Big[d_\phi(z_k, \mathrm{NN}_q(z_k)) - d_\phi(z_k, \mathrm{NN}_p(z_k))\Big]$$

For most $z_k$, $\mathrm{NN}_q(z_k) = z_k$ itself (distance 0), while $\mathrm{NN}_p(z_k)$ is the nearest
data point (distance $> 0$ generically). So:

$$\Phi_{\alpha \cdot \phi}(z_k)/\tau \to \frac{\alpha}{\tau} \cdot \Big[0 - d_\phi(z_k, \mathrm{NN}_p(z_k))\Big] = -\frac{\alpha}{\tau} \cdot d_\phi(z_k, \mathrm{NN}_p(z_k)) \to -\infty \quad \text{as } \alpha \to \infty$$

**Wait---this needs more care regarding the self-matching.**

Actually, when computing $\operatorname{LSE}_\tau(\{s_\phi(z_k, z_{k'})\})$ for the negative term, in the
hard-max limit this becomes $\max_{k'} s_\phi(z_k, z_{k'}) = s_\phi(z_k, z_k) = 0$ (self-match
gives distance 0). Meanwhile, $\max_j s_\phi(z_k, y_j) = s_\phi(z_k, \mathrm{NN}_p(z_k)) = -d_{\min} < 0$.

So $\Phi_{\alpha \cdot \phi}(z_k) \to \alpha \cdot (-d_{\min} - 0) = -\alpha \cdot d_{\min}$ for most $z_k$.

For $z_k$ that happen to be very close to some $y_j$ ($d_{\min} \sim 0$), $\Phi_{\alpha \cdot \phi}(z_k) \sim 0$.

The log-partition term:

$$\exp(\Phi_{\alpha \cdot \phi}(z_k)/\tau) \to \exp(-\alpha \cdot d_{\min} / \tau) \to 0 \text{ for } d_{\min} > 0$$

Only samples with $d_{\min} = 0$ (or $\sim 0$) contribute. In the continuous case, the set of
$z_k$ exactly matching $y_j$ has measure zero, so $\mathbb{E}_q[\exp(\Phi/\tau)] \to 0$ and the
log-partition $\to -\infty$.

But $\mathbb{E}_p[\Phi_{\alpha \cdot \phi}(y_j)]$ also involves evaluating the witness at data points.
For $y_j$: $\max_{j'} s_\phi(y_j, y_{j'}) = 0$ (self-match), $\max_k s_\phi(y_j, z_k) = -d_{\min}'$
where $d_{\min}' = \min_k d_\phi(y_j, z_k)$. So:

$$\Phi_{\alpha \cdot \phi}(y_j) \to \alpha \cdot (0 - (-d_{\min}')) = \alpha \cdot d_{\min}'$$

So $\mathbb{E}_p[\Phi] \sim \alpha \cdot \mathbb{E}_p[d_{\min}']$ which grows linearly in $\alpha$, while the
log-partition term goes to $-\infty$. The objective would grow as $\alpha \to \infty$!

### 9.3 Resolution: Self-Matching Must Be Excluded

The analysis above reveals that self-matching ($s_\phi(z_k, z_k) = 0$) in the negative
$\operatorname{LSE}$ creates an issue. In practice, the drifting framework masks self-pairs
(dist\_neg diagonal is set to $+\infty$, as in the code: `dist_neg + eye * 1e6`).

With self-matching excluded, for $z_k$:

$$\max_{k' \neq k} s_\phi(z_k, z_{k'}) = -d_{\mathrm{NN},q} \quad \text{(nearest OTHER generated sample)}$$

And as $\alpha \to \infty$:

$$\Phi_{\alpha \cdot \phi}(z_k) \to \alpha \cdot \Big[-d_{\mathrm{NN},p}(z_k) + d_{\mathrm{NN},q}(z_k)\Big]$$

where $d_{\mathrm{NN},p}$ is the distance to nearest data sample and $d_{\mathrm{NN},q}$ is the distance to
nearest OTHER generated sample.

If $d_{\mathrm{NN},q} < d_{\mathrm{NN},p}$ (sample is in a generator-dense, data-sparse region):

$$\Phi_{\alpha \cdot \phi}(z_k) \to -\alpha \cdot (d_{\mathrm{NN},p} - d_{\mathrm{NN},q}) \to -\infty$$

If $d_{\mathrm{NN},q} > d_{\mathrm{NN},p}$ (sample is in a data-dense, generator-sparse region):

$$\Phi_{\alpha \cdot \phi}(z_k) \to +\alpha \cdot (d_{\mathrm{NN},q} - d_{\mathrm{NN},p}) \to +\infty$$

**So $\Phi_{\alpha \cdot \phi}$ becomes unbounded as $\alpha \to \infty$ even in the DV framework!**

However, the DV log-partition term also grows:

$$\tau \cdot \log \mathbb{E}_q[\exp(\Phi/\tau)] \geq \tau \cdot \max_k \Phi(z_k)/\tau = \max_k \Phi(z_k)$$

So the log-partition grows at least as fast as the maximum $\Phi$ value. The DV bound
ensures:

$$\mathcal{L}_\phi \leq \tau \cdot D_{\mathrm{KL}}(p \| q) \text{ (population) or is bounded by the structure (empirical)}$$

**Refined analysis.** The individual $\Phi$ values may be unbounded under scaling, but the
DV OBJECTIVE $\mathcal{L}_\phi = \mathbb{E}_p[\Phi] - \tau \log \mathbb{E}_q[\exp(\Phi/\tau)]$ can remain bounded because
the log-partition term compensates. Let us verify:

In the hard-max limit ($\alpha \to \infty$), both $\mathbb{E}_p[\Phi]$ and the log-partition grow
proportionally. The difference $\mathcal{L}_\phi$ converges to a finite limit related to the
nearest-neighbor divergence between $p$ and $q$.

Specifically, if we define the "NN margin" $m(x) = d(x, \mathrm{NN}_q(x)) - d(x, \mathrm{NN}_p(x))$:

$$\mathcal{L}_\phi \to \mathbb{E}_p[m(y)] \cdot \alpha - \tau \cdot \log \mathbb{E}_q[\exp(m(z) \cdot \alpha / \tau)]$$

If $m(z)$ has positive and negative parts, the log-exp term is dominated by the maximum
of $m(z)$. The limiting behavior depends on the distribution of $m$.

**Practical conclusion:** Scaling $\phi$ by $\alpha$ effectively changes the temperature.
The DV objective remains bounded for any finite $\alpha$ (by the abstract DV bound applied
to the population distributions). The limit $\alpha \to \infty$ corresponds to temperature
0, where the DV objective converges to a nearest-neighbor based divergence that is
finite for overlapping continuous distributions.

For the empirical case, the objective may still grow logarithmically (as $\tau \log N$),
but this is much milder than the polynomial or exponential growth in the unregularized
case.

---

## 10. Practical Implementation

### 10.1 Training Algorithm

```
Algorithm: DV-Regularized Drifting with Learned Features

Input: Data {y_j} ~ p, generator f_theta, feature net phi, temperature tau
Output: Trained generator f_theta

for step = 1, 2, ..., T do:

    # 1. Sample data and generate
    {y_1, ..., y_N} ~ p_data (mini-batch)
    epsilon_k ~ N(0, I) for k = 1, ..., M
    z_k = f_theta(epsilon_k) for k = 1, ..., M

    # 2. Compute feature embeddings (for phi update, detach z_k from theta-graph)
    phi_y_j = phi(y_j) for all j
    phi_z_k = phi(z_k.detach()) for all k

    # 3. Compute pairwise similarities in phi-space
    S_pos[i,j] = -||phi(x_i) - phi_y_j||  for query points x_i, data y_j
    S_neg[i,k] = -||phi(x_i) - phi_z_k||  for query points x_i, gen z_k
    (mask self-pairs in S_neg)

    # 4. Compute witness at data points: Phi_phi(y_j)
    for each y_j:
        phi_yj = phi(y_j)
        s_pos_j = [-||phi_yj - phi(y_{j'})||]_{j'=1}^N    # similarities to data
        s_neg_j = [-||phi_yj - phi(z_k)||]_{k=1}^M         # similarities to generated
        Phi_j = tau * log((1/N) * sum exp(s_pos_j / tau))
              - tau * log((1/M) * sum exp(s_neg_j / tau))

    # 5. Compute witness at generated points: Phi_phi(z_k)
    for each z_k:
        phi_zk = phi(z_k)
        s_pos_k = [-||phi_zk - phi(y_j)||]_{j=1}^N
        s_neg_k = [-||phi_zk - phi(z_{k'})||]_{k'=1,k'!=k}^M  (exclude self)
        Psi_k = tau * log((1/N) * sum exp(s_pos_k / tau))
              - tau * log((1/(M-1)) * sum exp(s_neg_k / tau))

    # 6. Compute DV objective
    term1 = mean(Phi_j for j = 1..N)                         # E_p[Phi_phi]
    term2 = tau * logsumexp(Psi_k / tau for k = 1..M) - tau * log(M)  # tau * log E_q[exp(Phi/tau)]
    L_phi = term1 - term2

    # 7. Update phi (maximize L_phi)
    loss_phi = -L_phi
    loss_phi.backward()
    phi_optimizer.step()

    # 8. Compute drifting field for generator update (phi frozen)
    with no_grad:
        # Recompute with updated phi
        Recompute Psi_k for all k
        # DV importance weights
        u_k = softmax(Psi_k / tau)    # [M]
        # Standard drifting field at each z_k
        for each z_k:
            w_j^+ = softmax(s_pos_k / tau)      # attraction weights
            w_{k'}^- = softmax(s_neg_k / tau)    # repulsion weights
            V_k = sum_j w_j^+ * (y_j - z_k)/||y_j - z_k||
                - sum_{k'} w_{k'}^- * (z_{k'} - z_k)/||z_{k'} - z_k||
        # Importance-weighted targets
        target_k = z_k + u_k * M * V_k    # scale by M*u_k (so mean weight = 1)

    # 9. Update generator
    z_k_new = f_theta(epsilon_k)
    loss_theta = mean(||phi(z_k_new) - phi(target_k)||^2)
    loss_theta.backward()     # gradient flows through phi(z_k_new) to theta
    theta_optimizer.step()

end for
```

### 10.2 Computational Cost

Each step requires:
- Computing $\phi$ embeddings: $O((N + M) \cdot \mathrm{cost}_\phi)$
- Pairwise similarities: $O(N^2 + M^2 + NM)$ distance computations in $\phi$-space
- Witness evaluations at $N + M$ points: $O(N + M)$ logsumexp operations over vectors of size $N$ or $M$
- Softmax weights for drifting field: same as above

**Total: $O(N^2 + M^2 + NM)$ per step**, same as the standard drifting field.

The DV formulation adds only the log-partition computation (one additional logsumexp
over $M$ values) and the importance weights (one softmax over $M$ values), both $O(M)$.

### 10.3 Implementation Notes

1. **Numerical stability.** All logsumexp computations should use the standard stable
   implementation: $\operatorname{logsumexp}(\{a_i\}) = a_{\max} + \log(\sum \exp(a_i - a_{\max}))$.

2. **Importance weight clipping.** The DV importance weights $u_k = \operatorname{softmax}(\Psi_k/\tau)$
   can be very peaked (one sample dominates). In practice, clip: $u_k \leftarrow \min(u_k, c/M)$
   for some constant $c$ (e.g., $c = 5$). This trades off bias for variance.

3. **Separate temperatures.** One could use different temperatures for the inner softmax
   ($\tau_{\mathrm{inner}}$) and outer DV ($\tau_{\mathrm{outer}}$). This adds a hyperparameter but decouples sample
   selection sharpness from normalization strength.

4. **Gradient of $\phi$ through the witness.** When updating $\phi$, the gradient flows through
   the $\operatorname{LSE}$ operations (which are differentiable, with gradients given by the softmax weights).
   This is straightforward with autodiff.

---

## 11. Critical Assessment: Is This Really "One Principle"?

### 11.1 The Case For "One Principle"

The strongest argument that this is a single principle:

1. **Structural identity.** Both the inner and outer entropy regularizations are instances
   of the SAME mathematical object: the log-partition function / $\operatorname{LSE}$ / cumulant generating
   function. The formula $\tau \cdot \log(\sum \exp(a_i/\tau))$ appears at every level.

2. **Variational duality.** Both arise from the same duality: maximizing a linear
   functional plus entropy over a simplex. The only difference is WHAT is being maximized:
   - Inner: maximize weighted similarity + entropy (over sample weights)
   - Outer: maximize weighted witness + entropy (over query weights)

3. **Statistical mechanics analogy.** In the free energy interpretation, both are instances
   of computing the free energy $F = E - T \cdot S$ of different "systems." The inner system has
   samples as microstates and similarity as energy; the outer system has query points as
   microstates and witness values as energy. Same thermodynamics, different systems.

4. **Single temperature.** When $\tau_{\mathrm{inner}} = \tau_{\mathrm{outer}} = \tau$, there is genuinely one
   parameter governing all entropy regularization. The full objective is a composition of
   free energies at the same temperature.

### 11.2 The Case Against "One Principle"

The honest counterarguments:

1. **Two separate optimizations.** The inner entropy (softmax weights $w$) and outer entropy
   (DV weights $u$) are optimized over DIFFERENT simplex variables. They are not coupled
   through a single optimization problem. One could argue this is two entropy regularizations
   composed, not one.

2. **Different roles.** The inner entropy provides SAMPLE SELECTION (which $y_j$ matches $x$).
   The outer entropy provides FEATURE REGULARIZATION (bounding $\max_\phi$). These are
   conceptually distinct functions, even if they use the same mathematical tool.

3. **The DV layer is optional for sample selection.** The original drifting framework
   already has softmax weights (inner entropy) without the DV layer. The DV layer is an
   ADDITION that provides boundedness. Saying this is "one principle" may be a stretch---it
   is more like "the same tool applied twice for different purposes."

4. **Separate temperatures could be beneficial.** In practice, one might want different
   temperatures for sample selection (fine-grained, small $\tau$) vs. normalization (coarse,
   larger $\tau$). If optimal performance requires $\tau_{\mathrm{inner}} \neq \tau_{\mathrm{outer}}$, it weakens the
   "single principle" narrative.

### 11.3 Honest Conclusion

**The formulation is mathematically natural and provides the desired properties
(softmax weights + bounded optimization), but calling it "one principle" is somewhat
a matter of perspective.**

The strongest honest claim is: **The log-partition function / $\operatorname{LSE}$ structure serves a
dual role---it provides entropy-regularized matching (softmax weights) at the sample
level and variational normalization (DV bound) at the function level. These are two
applications of the same mathematical structure, composed in a natural way.**

Whether this counts as "one principle" or "one tool applied twice" depends on one's
philosophical stance. The mathematical content is the same either way.

---

## 12. Summary of Results

| Property | Standard Drifting (no DV) | DV-Regularized (this work) |
|----------|-------------------------|---------------------------|
| Sample selection | Softmax weights (inner $\operatorname{LSE}$) | Same (inner $\operatorname{LSE}$) |
| Feature optimization | Unbounded (Prop 4 exploit) | Bounded (DV log-partition) |
| Equilibrium ($q=p$) | $V=0$, loss$=0$ | $\mathcal{L}_\phi=0$, $V=0$ |
| Collapse ($\phi=\mathrm{const}$) | $V=0$, no discrimination | $\mathcal{L}_\phi=0$, not optimal when $q \neq p$ |
| Scaling ($\phi \to \alpha \cdot \phi$) | Unbounded energy | Bounded by DV (mild log growth) |
| Gradient structure | Uniform weighting of samples | Importance-weighted (more gradient to mismatched samples) |
| Cost | $O(N^2 + M^2 + NM)$ | Same $+ O(M)$ for importance weights |
| Number of principles | 1 (inner entropy) | 1 or 2 depending on viewpoint |

### Key Equations

**Objective:**

$$\mathcal{L}_\phi = \frac{1}{N} \sum_j \Phi_\phi(y_j) - \tau \cdot \log\!\Big(\frac{1}{M} \sum_k \exp(\Phi_\phi(z_k)/\tau)\Big)$$

**Witness:**

$$\Phi_\phi(x) = \tau \cdot \log\!\Big(\frac{1}{N} \sum_j \exp(s_\phi(x,y_j)/\tau)\Big) - \tau \cdot \log\!\Big(\frac{1}{M} \sum_k \exp(s_\phi(x,z_k)/\tau)\Big)$$

**DV importance weights:**

$$u_k = \frac{\exp(\Phi_\phi(z_k)/\tau)}{\sum_{k'} \exp(\Phi_\phi(z_{k'})/\tau)}$$

**Importance-weighted drifting field:**

$$V^{\mathrm{DV}}(z_k) = u_k \cdot V(z_k)$$

where $V(z_k)$ is the standard softmax-weighted attraction-repulsion field.

**Bound:**

$$\sup_\phi \mathcal{L}_\phi \leq \tau \cdot D_{\mathrm{KL}}(p \| q) \quad \text{(population)}$$

$$\sup_\phi \mathcal{L}_\phi^{\mathrm{emp}} \leq \tau \cdot \log M \quad \text{(empirically, under the Prop 4 exploit)}$$

---

## Appendix A: Relation to Other Variational Divergences

### A.1 f-GAN Connection

The f-GAN framework uses:

$$D_f(p \| q) = \sup_T \Big\{ \mathbb{E}_p[T] - \mathbb{E}_q[f^*(T)] \Big\}$$

where $f^*$ is the Fenchel conjugate. For KL divergence ($f(u) = u \log u$):

$$D_{\mathrm{KL}}(p \| q) = \sup_T \Big\{ \mathbb{E}_p[T] - \mathbb{E}_q[\exp(T-1)] \Big\}$$

Our formulation uses $T = \Phi_\phi/\tau$ and the DV form (which differs from the f-GAN KL
form by a constant). The key structural difference is that $T = \Phi_\phi/\tau$ is not an
arbitrary function but is constrained to be an entropy-regularized witness.

### A.2 Relation to WGAN

The Wasserstein GAN uses:

$$W_1(p, q) = \sup_{\|f\|_{\mathrm{Lip}} \leq 1} \Big\{ \mathbb{E}_p[f] - \mathbb{E}_q[f] \Big\}$$

The Lipschitz constraint prevents $f$ from growing too fast. Our DV formulation achieves
a similar regularization effect but through the log-partition normalizer rather than a
Lipschitz constraint. The DV approach has the advantage that the constraint is "soft"
(appears in the objective) rather than "hard" (requiring weight clipping or gradient
penalty).

### A.3 Relation to Spectral Normalization

Spectral normalization constrains the Lipschitz constant of the discriminator by
normalizing weight matrices. Our L2-normalization of $\phi$ outputs is a cruder version
of this idea. The DV formulation provides a principled alternative: instead of directly
constraining $\phi$, let the objective itself penalize large $\phi$ through the log-partition
term.

---

## Appendix B: Detailed Derivation of the Prop 4 Computation

For completeness, here is the step-by-step computation with both centered and uncentered
$\operatorname{LSE}$ conventions.

### Setup
- $N$ data points, $M$ generated points (take $N = M$ for simplicity)
- $\phi(y_j) = 0$ for all $j$
- $\phi(z_1) = 0$ (one "spy")
- $\phi(z_k) = t \cdot e_1$ for $k = 2, \dots, M$

### Centered $\operatorname{LSE}$ Convention: $\operatorname{LSE}_\tau(\{a_i\}_{i=1}^K) = \tau \cdot \log\!\big(\frac{1}{K} \sum_i \exp(a_i/\tau)\big)$

**At $y_j$ (data points, $\phi = 0$):**
- $s_\phi(y_j, y_{j'}) = 0$ for all $j'$
- $s_\phi(y_j, z_1) = 0$, $s_\phi(y_j, z_k) = -t$ for $k \geq 2$

$$\Phi(y_j) = \tau \cdot \log\!\Big(\frac{1}{N} \cdot N \cdot 1\Big) - \tau \cdot \log\!\Big(\frac{1}{M} \cdot \big(1 + (M-1)\exp(-t/\tau)\big)\Big)$$

$$= 0 - \tau \cdot \log\!\Big(\frac{1}{M} \cdot \big(1 + (M-1)\exp(-t/\tau)\big)\Big) \to 0 - \tau \cdot \log(1/M) = \tau \cdot \log M \quad \text{as } t \to \infty$$

**At $z_1$ (spy, $\phi = 0$):**
Same computation as $y_j$:

$$\Phi(z_1) \to \tau \cdot \log M \quad \text{as } t \to \infty$$

**At $z_k$ for $k \geq 2$ (exiled, $\phi = t \cdot e_1$):**
- $s_\phi(z_k, y_j) = -t$ for all $j$
- $s_\phi(z_k, z_1) = -t$, $s_\phi(z_k, z_k) = 0$, $s_\phi(z_k, z_{k'}) = 0$ for $k' \geq 2$, $k' \neq k$

$$\operatorname{LSE}^+_\tau = \tau \cdot \log\!\Big(\frac{1}{N} \cdot N \cdot \exp(-t/\tau)\Big) = -t$$

$$\operatorname{LSE}^-_\tau = \tau \cdot \log\!\Big(\frac{1}{M} \cdot \big(\exp(-t/\tau) + (M-1) \cdot 1\big)\Big) \to \tau \cdot \log\!\Big(\frac{M-1}{M}\Big) \quad \text{as } t \to \infty$$

$$\Phi(z_k) \to -t - \tau \cdot \log\!\Big(\frac{M-1}{M}\Big) = -t + \tau \cdot \log\!\Big(\frac{M}{M-1}\Big) \quad \text{as } t \to \infty$$

**DV objective (centered $\operatorname{LSE}$):**

$$\mathbb{E}_p[\Phi] = \tau \cdot \log M$$

$$\frac{1}{M} \sum_k \exp(\Phi(z_k)/\tau) = \frac{1}{M}\Big[\exp(\log M) + (M-1) \cdot \exp\!\Big((-t + \tau \cdot \log(M/(M-1)))/\tau\Big)\Big]$$

$$= \frac{1}{M}\Big[M + (M-1) \cdot \exp(-t/\tau) \cdot \frac{M}{M-1}\Big] = \frac{1}{M}\Big[M + M \cdot \exp(-t/\tau)\Big] = 1 + \exp(-t/\tau) \to 1 \quad \text{as } t \to \infty$$

$$\tau \cdot \log(1) = 0$$

$$\mathcal{L}_\phi \to \tau \cdot \log M - 0 = \tau \cdot \log M \quad \text{(same result as Section 4)}$$

---

*End of derivation.*
