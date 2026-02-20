# Direction 4: Entropy-Regularized $f$-Divergence via Convex Conjugate

## Complete Mathematical Derivation

---

## 0. Notation and Setup

Throughout, we work with:
- **Data distribution** $p_{\text{data}}$ with empirical samples $\{y_1, \ldots, y_N\}$
- **Generator distribution** $q_\theta$ with samples $\{z_1, \ldots, z_M\}$ where $z_k = f_\theta(\epsilon_k)$
- **Similarity** $s(x, y) = -\|x - y\|$ (or $s_\phi(x, y) = -\|\phi(x) - \phi(y)\|$ with learned features)
- **Temperature** $\tau > 0$
- **Simplex** $\Delta_N = \{w \in \mathbb{R}^N : w_i \geq 0, \sum_i w_i = 1\}$
- **Entropy** $H(w) = -\sum_i w_i \log w_i$
- **Log-sum-exp** $\operatorname{LSE}_\tau(\{a_i\}_{i=1}^N) = \tau \log(\sum_i \exp(a_i / \tau))$
- **Selection potential** $\Phi_\phi(x) = \operatorname{LSE}_\tau(\{s_\phi(x, y_j)\}_j) - \operatorname{LSE}_\tau(\{s_\phi(x, z_k)\}_k)$

**The problem**: When $\phi$ is a free neural network, $\max_\phi \Phi_\phi(x)$ is unbounded.
Specifically, $\Phi_\phi$ can reach $\tau \log N$ through the "Prop 4 exploit" where $\phi$
collapses all data to one point and scatters generator samples.

**The goal**: Find a single variational principle whose convex duality simultaneously
produces (a) softmax weights over samples and (b) bounded optimization over features.

---

## 1. The $f$-Divergence Variational Framework

### 1.1 Definition

For a convex function $f : \mathbb{R}_+ \to \mathbb{R}$ with $f(1) = 0$, the $f$-divergence is:

$$
D_f(p \| q) = \mathbb{E}_q\!\left[f\!\left(\frac{p(x)}{q(x)}\right)\right]
$$

The **variational representation** (Nguyen, Wainwright, Jordan 2010):

$$
D_f(p \| q) = \sup_T \left\{ \mathbb{E}_p[T(x)] - \mathbb{E}_q[f^*(T(x))] \right\} \tag{1}
$$

where $f^*$ is the **convex conjugate** (Fenchel-Legendre transform):

$$
f^*(u) = \sup_{t \geq 0} \{ ut - f(t) \}
$$

The supremum in (1) is over all measurable functions $T : \mathcal{X} \to \operatorname{dom}(f^*)$.

**Key property**: The optimal $T^*$ satisfies $T^*(x) = f'(p(x)/q(x))$, and the
objective value at $T^*$ equals $D_f(p \| q)$. This is bounded for any fixed $(p, q)$
because $D_f(p \| q)$ is a finite quantity (assuming absolutely continuous measures).

### 1.2 The convex conjugate as natural penalty

The term $-\mathbb{E}_q[f^*(T)]$ in (1) serves as a **penalty** that prevents $T$ from growing
unboundedly. Different choices of $f$ give different penalty structures:

| $f$-divergence | $f(t)$ | $f^*(u)$ | Domain of $f^*$ | Penalty behavior |
|---|---|---|---|---|
| KL | $t \log t$ | $\exp(u) - 1$ | all $\mathbb{R}$ | exponential growth |
| Reverse KL | $-\log t$ | $-1 - \log(-u)$ | $u < 0$ | log barrier at $u = 0$ |
| $\chi^2$ | $(t-1)^2$ | $u + u^2/4$ | all $\mathbb{R}$ | quadratic growth |
| Jensen-Shannon | $t \log t - (t+1)\log\!\left(\frac{t+1}{2}\right)$ | $-\log(2 - \exp(u))$ | $u < \log 2$ | hard barrier at $u = \log 2$ |
| $\alpha$-divergence | $\frac{t^\alpha - 1}{\alpha(\alpha-1)}$ | $\frac{(\max(0, 1 + (\alpha-1)u))^{\alpha/(\alpha-1)}}{\alpha} - \frac{1}{\alpha}$ | depends on $\alpha$ | interpolates between above |

---

## 2. Connecting LSE to Convex Conjugacy

### 2.1 LSE as a convex conjugate

The log-sum-exp function has a well-known variational characterization:

$$
\operatorname{LSE}_\tau(\{a_i\}_{i=1}^N) = \max_{w \in \Delta_N} \left[ \sum_i w_i a_i + \tau H(w) \right] \tag{2}
$$

This is precisely the **convex conjugate of the negative entropy barrier** restricted
to the simplex. More formally, define the negative entropy on $\Delta_N$:

$$
\Omega(w) = -H(w) = \sum_i w_i \log w_i
$$

Then (2) says:

$$
\operatorname{LSE}_\tau(a) = \tau \cdot \Omega^*(a/\tau)
$$

where $\Omega^*(b) = \max_{w \in \Delta_N} [\langle w, b \rangle - \Omega(w)] = \log(\sum_i \exp(b_i))$
is the convex conjugate of $\Omega$.

**The maximizer** is the softmax:

$$
w_i^* = \frac{\exp(a_i / \tau)}{\sum_j \exp(a_j / \tau)} = \operatorname{softmax}_\tau(a)_i
$$

### 2.2 The structural parallel

We now have two levels of convex conjugacy:

**Inner level (sample weighting):**

$$
\operatorname{LSE}_\tau(\{s(x, y_j)\}) = \max_{w \in \Delta} [\langle w, s \rangle + \tau H(w)]
$$

- Linear objective: $\langle w, s \rangle = \sum_j w_j s(x, y_j)$
- Regularizer: $\tau H(w)$ (entropy encourages spread across samples)
- Dual variable: $w$ (weights on samples)
- Optimizer: $\operatorname{softmax}$

**Outer level (test function selection):**

$$
D_f(p \| q) = \sup_T [\mathbb{E}_p[T] - \mathbb{E}_q[f^*(T)]]
$$

- Linear objective: $\mathbb{E}_p[T]$
- Regularizer: $-\mathbb{E}_q[f^*(T)]$ (penalizes large $T$ under $q$)
- Dual variable: $T$ (test function / critic)
- Optimizer: $T^* = f'(p/q)$

The **key insight**: Both levels have the form "maximize a linear functional minus a
convex penalty." The inner level regularizes the *weights* (preventing degenerate
assignment of samples), while the outer level regularizes the *test function*
(preventing unbounded growth of the critic).

---

## 3. Parameterizing the Critic Through the Drifting Architecture

### 3.1 The structured critic

In the standard $f$-GAN framework (Nowozin et al., 2016), the critic $T$ is a free
neural network. Here, we parameterize $T$ through the drifting field architecture:

$$
T_\phi(x) = \Phi_\phi(x) / \tau = \frac{1}{\tau} \left[\operatorname{LSE}_\tau(\{s_\phi(x, y_j)\}) - \operatorname{LSE}_\tau(\{s_\phi(x, z_k)\})\right] \tag{3}
$$

where $s_\phi(x, y) = -\|\phi(x) - \phi(y)\|$ and $\phi$ is the learnable feature map.

This is a **restricted** critic: instead of optimizing over all measurable functions,
we optimize over $T$ of the specific form (3).

### 3.2 The $f$-divergence objective with the structured critic

Substituting (3) into the variational formula (1):

$$
L_f(\phi) = \mathbb{E}_p[T_\phi(x)] - \mathbb{E}_q[f^*(T_\phi(x))] = \mathbb{E}_p[\Phi_\phi(x)/\tau] - \mathbb{E}_q[f^*(\Phi_\phi(x)/\tau)] \tag{4}
$$

We then solve:

$$
\max_\phi L_f(\phi)
$$

The hope: the $f^*$ penalty prevents the Prop 4 exploit from being optimal.

### 3.3 Recalling the Prop 4 exploit

When $\phi$ can freely manipulate the feature space, it can achieve:
- $\phi(y_j) \to$ single point $c$ for all data points
- $\phi(z_k)$ scattered far from $c$

Under this exploit:
- $s_\phi(x, y_j) \approx -\|\phi(x) - c\|$ for all $j$ (similar values)
- $\operatorname{LSE}_\tau(\{s_\phi(x, y_j)\}) \approx s_\phi(x, y_1) + \tau \log N$ (since all $N$ terms are equal)
- For $x = y_j$: $\Phi_\phi(y_j) \approx \tau \log N + O(1)$
- For $x = z_k$ (most of them): $\Phi_\phi(z_k) \approx -t$ for large $t$
- For the "lucky" $z_1$ closest to data: $\Phi_\phi(z_1) \approx \tau \log N$

We need to check whether $f^*$ penalizes this configuration enough to prevent it.

---

## 4. Analysis: KL Divergence ($f(t) = t \log t$)

### 4.1 Setup

For KL divergence: $f^*(u) = \exp(u) - 1$.

The objective (4) becomes:

$$
L_{\mathrm{KL}}(\phi) = \mathbb{E}_p[\Phi_\phi/\tau] - \mathbb{E}_q[\exp(\Phi_\phi/\tau) - 1] = \mathbb{E}_p[\Phi_\phi/\tau] - \mathbb{E}_q[\exp(\Phi_\phi/\tau)] + 1 \tag{5}
$$

### 4.2 Behavior under the Prop 4 exploit

Using empirical distributions $\hat{p} = \frac{1}{N} \sum_j \delta_{y_j}$ and $\hat{q} = \frac{1}{M} \sum_k \delta_{z_k}$:

$$
L_{\mathrm{KL}} = \frac{1}{N} \sum_j \Phi_\phi(y_j)/\tau - \frac{1}{M} \sum_k [\exp(\Phi_\phi(z_k)/\tau) - 1]
$$

Under the exploit:
- $\Phi_\phi(y_j) \approx \tau \log N$ for all $j$, so $\mathbb{E}_p[\Phi_\phi/\tau] \approx \log N$
- For most $z_k$ (say $k = 2,\ldots,M$): $\Phi_\phi(z_k) \approx -t$ for large $t$
  - $\exp(-t/\tau) \to 0$
- For $z_1$ (if it exists near the collapsed data point): $\Phi_\phi(z_1) \approx \tau \log N$
  - $\exp(\Phi_\phi(z_1)/\tau) \approx \exp(\log N) = N$

Therefore:

$$
\mathbb{E}_q[\exp(\Phi_\phi/\tau)] \approx \frac{1}{M} \cdot N + \frac{1}{M} \cdot (M-1) \cdot 0 = \frac{N}{M}
$$

And:

$$
L_{\mathrm{KL}} \approx \log N - \frac{N}{M} + 1
$$

### 4.3 Analysis of the bound

**Case $N = M$** (equal sample sizes):

$$
L_{\mathrm{KL}} \approx \log N - 1 + 1 = \log N
$$

This **grows with $N$**. So the KL penalty does not prevent the exploit from yielding
an ever-increasing objective as we increase sample size.

**But wait** -- is this actually a problem? Let's think more carefully.

The true $D_{\mathrm{KL}}(p \| q)$ is a property of the continuous distributions, independent of
sample size. For the *empirical* distributions $\hat{p}_N$ and $\hat{q}_M$, the $f$-divergence
between two discrete distributions on finite point sets can be very large (in fact,
$D_{\mathrm{KL}}(\hat{p} \| \hat{q}) = +\infty$ if the supports don't overlap, which they
generically don't for continuous distributions).

So the issue is that the $f$-divergence variational formula, applied to empirical
distributions with non-overlapping supports, gives $D_f(\hat{p} \| \hat{q}) = +\infty$
for KL (and most other $f$-divergences with steep conjugates). The exploit is simply
finding this infinity.

**This is a fundamental problem**: the $f$-divergence between empirical distributions
is typically infinite, so $\sup_T L_f(T) = +\infty$ for empirical distributions,
regardless of the $f^*$ penalty.

### 4.4 Connection to the Donsker-Varadhan bound

The KL variational representation is also known as the Donsker-Varadhan bound:

$$
D_{\mathrm{KL}}(p \| q) = \sup_T \left\{ \mathbb{E}_p[T] - \log \mathbb{E}_q[\exp(T)] \right\} \tag{6}
$$

Note that (6) differs from (5) in the position of the $\log$. In (5), we have
$\mathbb{E}_q[\exp(T)]$ directly, while (6) has $\log \mathbb{E}_q[\exp(T)]$. The DV bound (6) is tighter
and corresponds to:

$$
L_{\mathrm{DV}}(\phi) = \mathbb{E}_p[\Phi_\phi/\tau] - \log \mathbb{E}_q[\exp(\Phi_\phi/\tau)] \tag{7}
$$

Under the Prop 4 exploit:

$$
L_{\mathrm{DV}} \approx \log N - \log(N/M) = \log N - \log N + \log M = \log M
$$

For $N = M$: $L_{\mathrm{DV}} \approx \log N$. Still growing.

**However**, (7) has a key advantage: the $\log$ in front of $\mathbb{E}_q[\exp(T)]$ makes the
penalty much stronger. Let us check the scaling more carefully.

Actually, rewriting (7) for empirical distributions:

$$
L_{\mathrm{DV}} = \frac{1}{N} \sum_j T(y_j) - \log\!\left[\frac{1}{M} \sum_k \exp(T(z_k))\right]
$$

The second term is $\log \mathbb{E}_q[\exp(T)] = \log\!\left[\frac{1}{M} \sum_k \exp(T(z_k))\right]$.

If we attempt the exploit with $T(y_j) = \log N$ and $T(z_1) = \log N$, $T(z_k) = -t$:

$$
\text{Second term} = \log\!\left[\frac{1}{M}(N + (M-1)e^{-t})\right] \approx \log(N/M) \text{ for large } t
$$

So $L_{\mathrm{DV}} \approx \log N - \log(N/M) = \log M$, which grows with $M$.

**Verdict on KL**: The exponential penalty $\exp(\Phi/\tau)$ penalizes large positive
values of $\Phi$. But the exploit produces large positive $\Phi$ on data points (gaining
$\log N$ from the first term) and can afford one or a few large positive values among
generator samples (costing $N/M$ from the second term). For the standard form (5), the
cost is linear in $N$ while the gain is $\log N$, so the penalty *does* prevent
$L_{\mathrm{KL}} \to \infty$ for fixed $N$. But $L_{\mathrm{KL}}$ still scales as $\log N$, which is undesirable.

For the DV form (7), the $\log$ compresses the penalty, making it scale as $\log(N/M)$.
This is slightly better but still grows.

### 4.5 A subtlety: the exploit requires $\phi$ to actually achieve the collapse

The Prop 4 exploit assumes $\phi$ can perfectly collapse all $y_j$ to one point. In
practice, $\phi$ is parameterized by a neural network with finite capacity. The question
is whether the gradient dynamics under $L_{\mathrm{KL}}$ would drive $\phi$ toward this collapse.

For the KL objective: the gradient $\partial L_{\mathrm{KL}} / \partial \phi$ pushes to increase $\mathbb{E}_p[\Phi/\tau]$
and decrease $\mathbb{E}_q[\exp(\Phi/\tau)]$. The exponential penalty means that any $z_k$ with
large $\Phi_\phi(z_k)$ incurs a huge cost, which should push $\phi$ to separate such $z_k$
from data. But the exploit *collapses data to a point*, which is a different
mechanism -- it increases $\Phi$ for data points by making them see $N$ identical
neighbors, not by changing the data-to-generator geometry.

**Key question**: Does the exponential penalty provide a sufficient gradient signal
to prevent the initial stages of feature collapse? This requires analyzing the
gradient landscape, which we defer to Section 8.

---

## 5. Analysis: Reverse KL ($f(t) = -\log t$)

### 5.1 Setup

For reverse KL: $f^*(u) = -1 - \log(-u)$, defined for $u < 0$.

The objective:

$$
L_{\text{revKL}}(\phi) = \mathbb{E}_p[T_\phi] - \mathbb{E}_q[f^*(T_\phi)] = \mathbb{E}_p[T_\phi] - \mathbb{E}_q[-1 - \log(-T_\phi)] = \mathbb{E}_p[T_\phi] + \mathbb{E}_q[1 + \log(-T_\phi)]
$$

This requires $T_\phi(x) < 0$ everywhere, i.e., $\Phi_\phi(x) < 0$ for all $x$.

### 5.2 Feasibility constraint

Recall that $\Phi_\phi(x) = \operatorname{LSE}_\tau(\{s_\phi(x,y_j)\}) - \operatorname{LSE}_\tau(\{s_\phi(x,z_k)\})$.

When $q = p$ (equilibrium), we expect $\Phi_\phi(x) \approx 0$. But strictly $\Phi_\phi(x) < 0$
is impossible at equilibrium (for symmetric configurations, $\Phi = 0$).

More problematically, for data points $y_j$, we typically have $\Phi_\phi(y_j) > 0$ (they're
closer to other data points than to most generated samples). The constraint $T < 0$
cannot be satisfied at equilibrium.

### 5.3 Verdict

**The reverse KL is incompatible with the drifting architecture.** The domain
restriction $T < 0$ conflicts with the natural sign of $\Phi_\phi$ on data points.

One could try a shifted version $T_\phi(x) = \Phi_\phi(x)/\tau - c$ for some constant $c$,
but this introduces an additional parameter and breaks the structural elegance.

---

## 6. Analysis: Jensen-Shannon Divergence

### 6.1 Setup

The Jensen-Shannon divergence uses:

$$
f(t) = t \log t - (t + 1) \log\!\left(\frac{t + 1}{2}\right)
$$

$$
f^*(u) = -\log(2 - \exp(u)), \quad \text{for } u < \log 2
$$

This imposes a **hard barrier**: $T_\phi(x) < \log 2$ for all $x$.

The objective:

$$
L_{\mathrm{JS}}(\phi) = \mathbb{E}_p[\Phi_\phi/\tau] + \mathbb{E}_q[\log(2 - \exp(\Phi_\phi/\tau))] \tag{8}
$$

### 6.2 Behavior under the Prop 4 exploit

Under the exploit, $\Phi_\phi(y_j) \approx \tau \log N$. We need $\Phi_\phi(y_j)/\tau < \log 2$,
i.e., $\log N < \log 2$, i.e., $N < 2$.

**For any $N \geq 2$, the exploit violates the domain constraint!**

This means the JS divergence naturally prevents the Prop 4 exploit: if $\phi$ attempts
to collapse data points to gain the $\tau \log N$ bonus, it would push $\Phi/\tau$ beyond
$\log 2$, making the objective $-\infty$.

### 6.3 The barrier effect in detail

As $\Phi_\phi(x)/\tau$ approaches $\log 2$ from below:

$$
\log(2 - \exp(\Phi_\phi/\tau)) \to \log(2 - 2) = \log 0 = -\infty
$$

So even a single generator sample $z_k$ with $\Phi_\phi(z_k)/\tau$ near $\log 2$ sends the
objective to $-\infty$. The JS penalty creates an **impenetrable barrier**.

### 6.4 But does this kill useful signal?

The constraint $\Phi_\phi/\tau < \log 2$ means:

$$
\operatorname{LSE}_\tau(\{s_\phi(x,y_j)\}) - \operatorname{LSE}_\tau(\{s_\phi(x,z_k)\}) < \tau \log 2
$$

This is a very tight constraint. In the ideal case where $q = p$:
- $\Phi_\phi(x) = 0$ for all $x$ (positive and negative parts cancel)
- $T_\phi(x) = 0$

At equilibrium, $0 < \log 2$, so the constraint is satisfied with room to spare.

Away from equilibrium:
- $\Phi_\phi(y_j) > 0$ for data points (positive part dominates)
- $\Phi_\phi(z_k) < 0$ for generator samples far from data (negative part dominates)

The constraint says: the *maximum imbalance* between positive and negative parts
is at most $\tau \log 2$. This is tight but well-defined.

### 6.5 Optimal $\phi$ under JS

The objective (8) with the constraint creates a well-posed optimization:

$$
\max_\phi L_{\mathrm{JS}}(\phi) = \max_\phi \left\{ \mathbb{E}_p[\Phi_\phi/\tau] + \mathbb{E}_q[\log(2 - \exp(\Phi_\phi/\tau))] \right\}
$$

subject to the implicit constraint that $\Phi_\phi/\tau < \log 2$ everywhere on the
support of $q$.

Since the barrier prevents $\Phi_\phi$ from growing, the optimization will find a $\phi$
that best discriminates $p$ from $q$ *within* the constrained space. This is exactly the
behavior of the JS discriminator in the original GAN.

### 6.6 The value at equilibrium

When $q = p$: $\Phi_\phi(x) = 0$ for all $x$ (assuming symmetric similarity).

$$
L_{\mathrm{JS}}(\phi) = \mathbb{E}_p[0] + \mathbb{E}_q[\log(2 - \exp(0))] = 0 + \log(2 - 1) = \log 1 = 0
$$

And the true $D_{\mathrm{JS}}(p \| p) = 0$. So equilibrium is consistent.

When $q \neq p$, the optimal $\phi$ produces:

$$
L_{\mathrm{JS}}(\phi^*) = D_{\mathrm{JS}}(\hat{p} \| \hat{q})
$$

which is bounded in $[0, \log 2]$ for JS divergence.

### 6.7 Verdict on JS

**Pros:**
- Hard barrier at $\log 2$ prevents the Prop 4 exploit completely
- Objective is bounded in $[0, \log 2]$
- Correct equilibrium at $q = p$

**Cons:**
- The barrier at $\log 2$ may be too restrictive for learning
- The constraint $\Phi_\phi/\tau < \log 2$ limits how much discriminative power
  the drifting architecture can express
- In early training when $q$ is far from $p$, the optimal $\Phi$ would want to be large
  positive on data and large negative on generated samples, but the $\log 2$ barrier
  on the positive side limits this

**Critical concern:** The JS barrier constrains $T < \log 2$, but the drifting field
$V$ is derived from the *gradient* of $\Phi_\phi$, not from $\Phi_\phi$ itself. Even with
bounded $\Phi_\phi$, the gradient could provide a useful training signal. The issue is
whether the *maximization over $\phi$* can find a good $\phi$ when the objective is
tightly constrained. In early training, $L_{\mathrm{JS}}$ may be nearly flat with respect to $\phi$,
leading to slow convergence of the feature learning.

---

## 7. Analysis: $\chi^2$ Divergence ($f(t) = (t-1)^2$)

### 7.1 Setup

For $\chi^2$: $f^*(u) = u + u^2/4$.

$$
L_{\chi^2}(\phi) = \mathbb{E}_p[\Phi_\phi/\tau] - \mathbb{E}_q[\Phi_\phi/\tau + (\Phi_\phi/\tau)^2/4] = \mathbb{E}_p[\Phi_\phi/\tau] - \mathbb{E}_q[\Phi_\phi/\tau] - \frac{1}{4}\mathbb{E}_q[(\Phi_\phi/\tau)^2] \tag{9}
$$

### 7.2 Structure

This has a clean interpretation:
- First two terms: difference of means (like an IPM / MMD witness)
- Third term: quadratic penalty on the critic's magnitude under $q$

### 7.3 Behavior under the Prop 4 exploit

Under the exploit with $\Phi(y_j) \approx \tau \log N$ and $\Phi(z_k) \approx -t$ (most) or $\tau \log N$ (one):

$$
\mathbb{E}_p[\Phi/\tau] \approx \log N
$$

$$
\mathbb{E}_q[\Phi/\tau] \approx \frac{1}{M}(\log N + (M-1)(-t/\tau)) \approx \frac{\log N}{M} - \frac{t(M-1)}{M\tau}
$$

$$
\mathbb{E}_q[(\Phi/\tau)^2] \approx \frac{1}{M}((\log N)^2 + (M-1)(t/\tau)^2)
$$

For large $t$:

$$
L_{\chi^2} \approx \log N - \frac{\log N}{M} + \frac{t(M-1)}{M\tau} - \frac{1}{4M}(\log N)^2 - \frac{(M-1)(t/\tau)^2}{4M}
$$

The $t^2$ term in the penalty dominates for large $t$. Taking derivative w.r.t. $t$:

$$
\frac{\partial L}{\partial t} = \frac{M-1}{M\tau} - \frac{(M-1)t}{2M\tau^2} = 0 \implies t^* = 2\tau
$$

So the optimal exploit has finite $t = 2\tau$, and:

$$
L_{\chi^2} \approx \log N - O(1) - \frac{1}{4M}(\log N)^2
$$

For large $N$: $L_{\chi^2} \approx \log N - (\log N)^2/(4M)$. If $M = N$:

$$
L_{\chi^2} \approx \log N - \frac{(\log N)^2}{4N}
$$

which still grows as $\log N$. The quadratic penalty slows the growth but doesn't
eliminate it.

### 7.4 Verdict on $\chi^2$

The quadratic penalty provides moderate regularization. It prevents the exploit from
sending $t \to \infty$ (the scattered generator samples have bounded distance) but
doesn't prevent the $\log N$ growth from data collapse. **Insufficient for full
boundedness.**

---

## 8. The Deeper Connection: Two Levels of Convex Conjugacy

### 8.1 Formal statement

We now make the structural parallel precise. Both levels of the drifting $f$-divergence
framework involve the pattern:

$$
\sup_{\text{variable} \in \text{domain}} \left\{ \text{linear\_term}(\text{variable}) - \text{convex\_penalty}(\text{variable}) \right\}
$$

**Level 1 (Inner): Entropy-regularized assignment**

For each $x$, the positive-part potential is:

$$
\operatorname{LSE}_\tau(\{s(x, y_j)\}) = \max_{w \in \Delta_N} \left[\sum_j w_j s(x, y_j) + \tau H(w)\right] = \max_{w \in \Delta_N} \left[\langle w, s(x, \cdot) \rangle - \tau \Omega(w)\right]
$$

where $\Omega(w) = -H(w) = \sum w_i \log w_i$ is the negative entropy.

Equivalently: $\operatorname{LSE}_\tau(a) = \tau \cdot \Omega^*(a/\tau)$, the **scaled convex conjugate of
negative entropy**.

- **Variable**: $w \in \Delta_N$ (sample weights)
- **Linear term**: $\langle w, s(x, \cdot) \rangle$
- **Convex penalty**: $\tau \cdot \Omega(w) = -\tau H(w)$
- **Optimizer**: $w^* = \operatorname{softmax}_\tau(s(x, \cdot))$
- **Effect**: spreads weight across similar samples, prevents hard assignment

**Level 2 (Outer): $f$-divergence variational bound**

$$
D_f(p \| q) = \sup_T \left[\mathbb{E}_p[T] - \mathbb{E}_q[f^*(T)]\right]
$$

- **Variable**: $T$ (test function, parameterized by $\phi$)
- **Linear term**: $\mathbb{E}_p[T]$
- **Convex penalty**: $\mathbb{E}_q[f^*(T)]$
- **Optimizer**: $T^* = f'(p/q)$ (for absolutely continuous distributions)
- **Effect**: prevents $T$ from growing unboundedly, regularizes the critic

### 8.2 The nesting

The full objective nests both levels:

$$
L_f(\phi) = \mathbb{E}_p[T_\phi] - \mathbb{E}_q[f^*(T_\phi)]
$$

where

$$
T_\phi(x) = \frac{1}{\tau}\left\{\max_{w^+ \in \Delta_N}\left[\langle w^+, s_\phi(x,\cdot) \rangle + \tau H(w^+)\right] - \max_{w^- \in \Delta_M}\left[\langle w^-, s_\phi(x,\cdot) \rangle + \tau H(w^-)\right]\right\}
$$

So we have:

$$
\max_\phi \left\{ \mathbb{E}_p[\text{outer\_conjugate}(\phi)] \right\}
$$

where

$$
\text{outer\_conjugate}(\phi) = \mathbb{E}_p[T_\phi] - \mathbb{E}_q[f^*(T_\phi)]
$$

and $T_\phi$ itself involves inner conjugates (the $\operatorname{LSE}$).

### 8.3 The question of unification

Can these two levels be merged into a single convex conjugate?

Consider the objective:

$$
\max_\phi \max_{w^+, w^-} \left\{ \mathbb{E}_p[\langle w^+(x), s_\phi(x,\cdot) \rangle + \tau H(w^+(x))] - \mathbb{E}_p[\langle w^-(x), s_\phi(x,\cdot) \rangle + \tau H(w^-(x))] \right\} \quad \text{(WRONG)}
$$

This doesn't work because the inner max is per-sample while the outer max is over
the function class.

The fundamental issue: the inner conjugate (over $w$) is a **pointwise** operation
(for each $x$, independently choose weights), while the outer conjugate (over $\phi$)
is a **global** operation (one $\phi$ for all $x$). These operate at different scales and
cannot be trivially merged.

### 8.4 When IS it one principle?

There is one special case where the two levels merge: when $f$ = negative entropy
($\Omega$), so that $f^* = \exp(\cdot) - 1$ (the KL case). Then:

- Inner conjugate: $\Omega^* = \operatorname{LSE}$ (log-sum-exp)
- Outer conjugate: $\Omega^* = \exp(\cdot) - 1$ (same family!)

In the KL case, the inner level produces $T = (\operatorname{LSE} - \operatorname{LSE})/\tau$, and the outer level
penalizes $T$ through $\exp(T) - 1$. Both are manifestations of the **exponential
family duality** between entropy and log-partition function.

This is the connection to Direction 3 (Donsker-Varadhan): the DV bound

$$
D_{\mathrm{KL}}(p \| q) = \sup_T \left\{ \mathbb{E}_p[T] - \log \mathbb{E}_q[\exp(T)] \right\}
$$

uses $\log \mathbb{E}_q[\exp(T)]$ as the penalty, which is itself an $\operatorname{LSE}$ over the $q$-distribution:

$$
\log \mathbb{E}_q[\exp(T)] = \log \int \exp(T(x))\, dq(x)
$$

In the empirical case:

$$
\log \frac{1}{M} \sum_k \exp(T(z_k)) = \operatorname{LSE}_0(\{T(z_k)\}) - \log M
$$

**This is literally a log-sum-exp** -- the same operation used in the inner level to
compute the drifting potential!

So in the KL/DV case: **both levels use the same convex conjugate** (the conjugate of
negative entropy), just applied to different objects:
- Inner: applied to the similarity vector $s(x, \cdot)$ to produce softmax weights
- Outer: applied to the critic values $\{T(z_k)\}$ to produce the normalizing constant

This is genuinely "one principle" -- but it's specifically the KL principle.

---

## 9. The Circular Connection

### 9.1 Stating the circularity

We wanted: choose $f$ so that $f^*$ provides the regularization. We found that the most
natural choice is $f$ = negative entropy (KL), because then $f^*$ matches the inner
conjugate. But this is circular:

1. We started with entropy regularization in the inner level (producing softmax)
2. We asked: what $f$-divergence has the same structure in the outer level?
3. Answer: KL, because KL's conjugate IS the exponential / log-partition / $\operatorname{LSE}$
4. But we already knew (from Direction 3) that the Donsker-Varadhan / KL bound is
   the natural outer-level companion to inner entropy

The "one principle" is: **negative entropy and its convex conjugate (log-partition /
$\operatorname{LSE}$ / softmax) appear at every level of the drifting framework when we choose KL
divergence.** This is not a coincidence but a consequence of the exponential family
being self-conjugate in a precise sense.

### 9.2 What we learn from the circularity

The circularity is actually informative. It tells us:

**Theorem (Informal):** The only $f$-divergence where both inner (softmax) and outer ($f^*$)
regularization are instances of the *same* convex conjugate is
the KL divergence.

*Sketch:* The inner level uses $\Omega^*(a) = \log \sum \exp(a_i)$ as the regularizer
(conjugate of negative entropy $\Omega$). For the outer level to use the same
regularizer, we need $f^*$ to be of the exponential form, i.e., $f^*(u) = c \cdot \exp(u) + d$
for some constants. This corresponds to $f(t) = c \cdot t \cdot (\log t - 1) + d \cdot t + \text{const}$,
which (up to affine terms that don't affect the divergence) is the KL divergence
$f(t) = t \log t$.

### 9.3 Implications

If we insist on "one principle," we are forced to the KL divergence. Any other
$f$-divergence introduces a *second* convex function ($f$, different from negative
entropy), making it genuinely two principles.

This doesn't mean other $f$-divergences are useless -- they may provide better
practical regularization. But the aesthetic goal of "one principle" uniquely selects
KL.

---

## 10. The KL/DV Objective in Detail (Revisited with Awareness)

Given the analysis in Sections 4 and 9, we revisit the KL case with the DV bound,
which is the most natural "one principle" choice.

### 10.1 The Donsker-Varadhan objective

$$
L_{\mathrm{DV}}(\phi) = \mathbb{E}_p[\Phi_\phi/\tau] - \log \mathbb{E}_q[\exp(\Phi_\phi/\tau)] \tag{10}
$$

### 10.2 The boundedness question (again)

We showed in Section 4.4 that under the Prop 4 exploit, $L_{\mathrm{DV}} \approx \log M$. This
grows with sample size. However, let us be more careful.

**Claim:** For the true (continuous) distributions $p$ and $q$, and for $T$ in the class
of structured critics (3), $\sup_\phi L_{\mathrm{DV}}(\phi) = D_{\mathrm{KL}}(p \| q)$.

This is bounded and independent of sample size. The issue is that with *empirical*
distributions, the supremum can exceed $D_{\mathrm{KL}}(p \| q)$ because the empirical distributions
are not equal to the true distributions.

**The real question:** Is the empirical $L_{\mathrm{DV}}$ well-behaved?

For the empirical DV bound:

$$
L_{\mathrm{DV}}^{\text{emp}}(\phi) = \frac{1}{N} \sum_j T_\phi(y_j) - \log\!\left[\frac{1}{M} \sum_k \exp(T_\phi(z_k))\right]
$$

The second term provides the penalty. Note that:

$$
\log\!\left[\frac{1}{M} \sum_k \exp(T_\phi(z_k))\right] \geq \max_k T_\phi(z_k) - \log M
$$

So: $L_{\mathrm{DV}}^{\text{emp}} \leq \frac{1}{N} \sum_j T_\phi(y_j) - \max_k T_\phi(z_k) + \log M$

If $T_\phi$ is "smooth" (which the structured critic (3) is, since $\operatorname{LSE}$ is smooth and
$\phi$ is a neural network), then $\max_k T_\phi(z_k)$ should be close to $\max_j T_\phi(y_j)$
when $p$ and $q$ overlap. This prevents unbounded growth.

When $p$ and $q$ have disjoint supports (early training), $\max_k T_\phi(z_k)$ can be much
smaller than $T_\phi$ on data, and the bound becomes loose. But the log-partition penalty
still provides *some* regularization.

### 10.3 Gradient of $L_{\mathrm{DV}}$ w.r.t. generated samples

For the generator update, we need:

$$
\nabla_{z_k} L_{\mathrm{DV}} = -\nabla_{z_k} \log \mathbb{E}_q[\exp(T_\phi)] = -\frac{\exp(T_\phi(z_k))}{\sum_l \exp(T_\phi(z_l))} \cdot \nabla_{z_k} T_\phi(z_k) = -\operatorname{softmax}(\{T_\phi(z_l)\})_k \cdot \nabla_{z_k} T_\phi(z_k)
$$

where $\nabla_{z_k} T_\phi(z_k) = \nabla_{z_k} \Phi_\phi(z_k)/\tau$.

Now, $\nabla_x \Phi_\phi(x)$ is related to the drifting field $V_\phi(x)$:

$$
\nabla_x \operatorname{LSE}_\tau(\{s_\phi(x, y_j)\}) = \sum_j w^+_j \nabla_x s_\phi(x, y_j)
$$

$$
\nabla_x \operatorname{LSE}_\tau(\{s_\phi(x, z_k)\}) = \sum_k w^-_k \nabla_x s_\phi(x, z_k)
$$

The drifting field is:

$$
V_\phi(x) = \sum_j w^+_j (y_j - x) - \sum_k w^-_k(z_k - x)
$$

(in the original input space with $s_\phi(x,y) = -\|\phi(x) - \phi(y)\|$, the gradient of
$\Phi$ w.r.t. $x$ involves the chain rule through $\phi$, which complicates the relationship
between $\nabla_x \Phi$ and $V_\phi$. But the structure is analogous.)

So the gradient of $L_{\mathrm{DV}}$ involves:
1. A **reweighting** of the per-sample gradients by $\operatorname{softmax}(\{T_\phi(z_k)\})$
2. Applied to the **drifting field** $\nabla T_\phi$

This reweighting concentrates the generator update on the $z_k$ with highest $T_\phi$
(those most confused with data), which makes intuitive sense.

### 10.4 Connection to importance-weighted drifting

The DV gradient gives a weighted drifting field:

$$
V_{\mathrm{DV}}(z_k) = -\operatorname{softmax}(\{T_\phi(z_l)\})_k \cdot V_\phi(z_k)
$$

This is the standard drifting field $V_\phi(z_k)$ reweighted by how "data-like" each
generated sample is. Samples that already match data well (high $T_\phi$) get more
weight in the update, while outliers (low $T_\phi$) are down-weighted.

**This is importance weighting!** The DV bound naturally introduces importance weights
over generated samples, prioritizing those closest to the data distribution.

---

## 11. Property Checks

We check the three key properties for the most promising candidates: JS and KL/DV.

### 11.1 Collapse immunity ($\phi$ = constant)

When $\phi(x) = c$ for all $x$:
- $s_\phi(x, y) = -\|c - c\| = 0$ for all $x, y$
- $\operatorname{LSE}_\tau(\{0, \ldots, 0\}) = \tau \log N$ (all terms equal)
- $\Phi_\phi(x) = \tau \log N - \tau \log M = \tau \log(N/M)$
- For $N = M$: $\Phi_\phi(x) = 0$ for all $x$
- $T_\phi(x) = 0$

**KL/DV:** $L_{\mathrm{DV}} = \mathbb{E}_p[0] - \log \mathbb{E}_q[\exp(0)] = 0 - \log 1 = 0$
**JS:** $L_{\mathrm{JS}} = \mathbb{E}_p[0] + \mathbb{E}_q[\log(2 - \exp(0))] = 0 + \log 1 = 0$

Both give $L = 0$ at collapse. Is this the minimum?

For KL/DV: $L_{\mathrm{DV}} \geq 0$ (since $D_{\mathrm{KL}} \geq 0$) and $L_{\mathrm{DV}} = 0$ iff $p = q$. If the structured
critic can achieve the supremum, then $L_{\mathrm{DV}} > 0$ when $p \neq q$, and $L_{\mathrm{DV}} = 0$ is NOT the
minimum but rather the equilibrium. However, $\phi$ = constant gives $L_{\mathrm{DV}} = 0$ *even
when $p \neq q$*, so it appears that collapse is a spurious fixed point of the $\phi$
optimization (not a maximum of $L$, but a critical point with $L = 0$).

**Is collapse a local maximum?** If we perturb $\phi$ slightly from constant, does $L$
increase? Yes: any non-trivial $\phi$ can distinguish $p$ from $q$ (assuming $p \neq q$),
producing $L_{\mathrm{DV}} > 0$. So collapse is a **saddle point** or **minimum** of $L_{\mathrm{DV}}$ over
$\phi$, not a maximum. The optimization $\max_\phi L_{\mathrm{DV}}$ naturally escapes collapse.

This is a **positive result**: the KL/DV objective is collapse-immune in the sense
that $\phi$ = constant is not a local maximum of $L_f(\phi)$.

### 11.2 Scaling immunity ($\phi \to \alpha \cdot \phi$)

When $\phi \to \alpha \cdot \phi$:
- $s_\phi(x, y) = -\|\alpha \cdot \phi(x) - \alpha \cdot \phi(y)\| = -\alpha \cdot \|\phi(x) - \phi(y)\| = \alpha \cdot s_\phi(x, y)$

(assuming $\alpha > 0$)

- $\operatorname{LSE}_\tau(\{\alpha \cdot s_\phi(x, y_j)\}) = \tau \cdot \log \sum_j \exp(\alpha \cdot s_\phi(x, y_j) / \tau)$

This is NOT equal to $\alpha \cdot \operatorname{LSE}_\tau(\{s_\phi(x, y_j)\})$. Instead, it's
$\operatorname{LSE}_{\tau/\alpha}(\{s_\phi(x, y_j)\})$ -- the same as reducing the temperature from $\tau$ to $\tau/\alpha$.

As $\alpha \to \infty$:
- $\operatorname{LSE}_{\tau/\alpha}(\{s_\phi(x, y_j)\}) \to \max_j s_\phi(x, y_j) = -\min_j \|\phi(x) - \phi(y_j)\|$
- $\Phi_\phi(x) \to [-\min_j \|\phi(x) - \phi(y_j)\|] - [-\min_k \|\phi(x) - \phi(z_k)\|] = \min_k \|\phi(x) - \phi(z_k)\| - \min_j \|\phi(x) - \phi(y_j)\|$
- $T_\phi(x) = \Phi_\phi(x)/\tau \to (\alpha/\tau)[\min_k \|\phi(x) - \phi(z_k)\| - \min_j \|\phi(x) - \phi(y_j)\|]$

which grows linearly in $\alpha$.

**For KL/DV:** $L_{\mathrm{DV}}$ involves $\log \mathbb{E}_q[\exp(T)]$, which grows (roughly) linearly with
the maximum of $T$, so $L_{\mathrm{DV}}$ grows linearly in $\alpha$. **Not scaling-immune.**

**For JS:** The barrier at $\log 2$ prevents $T$ from growing, so as $\alpha$ increases,
$L_{\mathrm{JS}}$ hits the barrier and becomes $-\infty$. **Scaling is killed by the barrier.**

**For $\chi^2$:** $L_{\chi^2}$ has a quadratic penalty on $T^2$, so $L_{\chi^2}$ eventually
decreases as $\alpha$ grows (the penalty overtakes the gain). There exists an
optimal $\alpha^*$ that balances the two. **Scaling is controlled but not eliminated.**

### 11.3 Equilibrium ($L = 0$ iff $q = p$?)

**KL/DV:** $L_{\mathrm{DV}}(\phi) \leq D_{\mathrm{KL}}(p \| q)$ for any $\phi$. If the structured critic class
is rich enough to achieve the supremum, then $\max_\phi L_{\mathrm{DV}} = D_{\mathrm{KL}}(p \| q) = 0$ iff
$p = q$. The forward direction is clear: $p = q \Rightarrow L_{\mathrm{DV}} = 0$ for all $\phi$. The reverse
($L_{\mathrm{DV}} = 0$ for all $\phi \Rightarrow p = q$) requires the critic class to be discriminating,
which depends on the expressiveness of $\phi$ and the $\operatorname{LSE}$ architecture.

**JS:** Similarly, $\max_\phi L_{\mathrm{JS}} = D_{\mathrm{JS}}(p \| q) = 0$ iff $p = q$ (for sufficiently rich
$\phi$).

Both have correct equilibrium *in principle*, but the structured critic may not be
expressive enough to achieve the supremum. This is a standard issue in variational
divergence estimation.

---

## 12. Comparison Table

| Property | KL/DV | JS | $\chi^2$ | Reverse KL |
|---|---|---|---|---|
| Well-defined? | Yes | Yes | Yes | No (domain issue) |
| Exploit bounded? | No ($\log N$) | Yes (barrier at $\log 2$) | Partially | N/A |
| Collapse-immune? | Yes (saddle pt) | Yes (saddle pt) | Yes (saddle pt) | N/A |
| Scaling-immune? | No | Yes (kills scaling) | Partially (optimal $\alpha$) | N/A |
| Correct equilibrium? | Yes | Yes | Yes | N/A |
| Useful gradient? | Yes (importance-weighted $V$) | Unclear (tight barrier) | Yes (quadratic penalty) | N/A |
| "One principle"? | Yes (KL = entropy self-dual) | No (two different $f$'s) | No | N/A |

---

## 13. Proposed Custom $f$-Divergence

Given the analysis, no standard $f$-divergence perfectly satisfies all desiderata. Let
us consider whether a custom $f$ can be designed.

### 13.1 Desiderata for $f$

We want $f$ such that:
1. **$f^*$ is the log-partition function** (matching the inner $\operatorname{LSE}$): $f^*(u) = \log(1 + \exp(u))$ or similar
2. **$f^*(u)$ grows super-linearly** for large $u$ (preventing unbounded exploit)
3. **$f^*(u)$ is smooth** (allowing gradient-based optimization)
4. **$D_f$ has correct equilibrium** at $p = q$

### 13.2 Candidate: $f^*(u) = \tau \cdot \log(1 + \exp(u/\tau))$

This is the **softplus** function, scaled by $\tau$. The corresponding $f$ is:

$$
f(t) = \sup_u \{tu - \tau \log(1 + \exp(u/\tau))\}
$$

Taking the derivative and setting to zero:

$$
t = \tau \cdot \frac{1}{\tau} \cdot \frac{\exp(u/\tau)}{1 + \exp(u/\tau)} = \sigma(u/\tau)
$$

where $\sigma$ is the sigmoid function. So $u/\tau = \sigma^{-1}(t) = \log(t/(1-t))$ for
$t \in (0, 1)$.

$$
f(t) = t \cdot \tau \cdot \log(t/(1-t)) - \tau \cdot \log(1 + t/(1-t))
$$

$$
= \tau \cdot [t \cdot \log(t/(1-t)) - \log(1/(1-t))]
$$

$$
= \tau \cdot [t \cdot \log t - t \cdot \log(1-t) + \log(1-t)]
$$

$$
= \tau \cdot [t \cdot \log t + (1-t) \cdot \log(1-t)] \quad \text{for } t \in (0,1)
$$

$$
= -\tau \cdot H_{\text{binary}}(t)
$$

where $H_{\text{binary}}(t) = -t \log t - (1-t) \log(1-t)$ is the binary entropy.

**Wait** -- this is (a scaled version of) the Jensen-Shannon generator! Specifically:

$$
f(t) = \tau \cdot [t \log t + (1-t) \log(1-t)]
$$

Adding constants to make $f(1) = 0$:
$f(t) = \tau \cdot [t \log t + (1-t) \log(1-t) - 0 - 0]$ ... but $f(1) = \tau \cdot [0 + 0] = 0$. Good.

Actually, this is not quite JS. The standard JS generator is:

$$
f_{\mathrm{JS}}(t) = t \log t - (t+1) \log\!\left(\frac{t+1}{2}\right)
$$

Our $f(t) = \tau \cdot [t \log t + (1-t) \log(1-t)]$ is defined for $t \in (0,1)$ and equals
$-\tau$ times binary entropy. This defines a divergence only between distributions where
$p(x)/q(x) \in (0,1)$ a.e., which means $p(x) < q(x)$ everywhere. This is too
restrictive.

### 13.3 Relaxed candidate: $f^*(u) = \log(1 + \exp(u))$ (softplus, $\tau = 1$)

$$
f(t) = t \log t + (1-t) \log(1-t) \quad \text{for } t \in (0, 1)
$$

$$
f(t) = +\infty \quad \text{for } t \geq 1 \text{ or } t \leq 0
$$

This divergence is only finite when $p \ll q$ and $p/q < 1$ a.e., i.e., $p(x) < q(x)$ for
all $x$. This is the **reverse $\chi^2$** type constraint and is too restrictive
for general use.

### 13.4 A more practical custom $f$

Let us try: $f^*(u) = \exp(u) - 1 + \lambda \cdot u^2/2$, combining the KL exponential penalty
with a quadratic regularizer. Then:

$$
L_{\text{custom}} = \mathbb{E}_p[T] - \mathbb{E}_q[\exp(T) - 1 + \lambda T^2/2]
$$

The quadratic term provides additional regularization against large $T$. The corresponding
$f$ can be computed numerically but lacks a clean closed form.

This is arguably "two principles" (KL + quadratic), not one. But practically, the
added quadratic penalty could help stabilize training.

---

## 14. The Drifting Field from the $f$-Divergence Objective

### 14.1 General derivation

For a generic $f$-divergence with the structured critic $T_\phi(x) = \Phi_\phi(x)/\tau$, the
training has two parts:

**$\Phi$ (critic) update:** $\max_\phi L_f(\phi) = \max_\phi \{\mathbb{E}_p[T_\phi] - \mathbb{E}_q[f^*(T_\phi)]\}$

**Generator update:** $\min_\theta \mathbb{E}_{\epsilon}[\|V_\phi(f_\theta(\epsilon))\|^2]$

The drifting field $V_\phi$ is computed from the *gradient of $\Phi_\phi$*, not from the
$f$-divergence objective directly. The $f$-divergence only regularizes *$\phi$*, while the
generator still follows the drifting field.

### 14.2 The crucial separation

This reveals an important structural point: **the $f$-divergence regularization operates
on the $\phi$-learning, not on the generator-learning.** The generator still minimizes
$\|V\|^2$ using the drifting field, which is unchanged.

The change is:
- Standard drifting: $\max_\phi \|V_\phi\|^2$ (unbounded!)
- $f$-divergence regularized: $\max_\phi L_f(\phi)$ (bounded by $D_f(p\|q)$)

The generator objective is the same in both cases. Only the $\phi$ objective changes.

### 14.3 Alternative: $f$-divergence as generator objective

Could we replace $\|V\|^2$ with $L_f$ as the generator objective too?

$$
\min_\theta \max_\phi L_f(\phi) = \min_\theta \max_\phi \left\{\mathbb{E}_p[T_\phi] - \mathbb{E}_{q_\theta}[f^*(T_\phi)]\right\}
$$

This is exactly the $f$-GAN objective! The min-max game recovers the standard $f$-GAN
training, with the twist that the critic $T_\phi$ has the structured form (3) instead
of being a free neural network.

This is a valid approach but changes the generator training fundamentally: instead of
following the drifting field $V$, the generator minimizes the $f$-divergence directly.
The drifting field structure (softmax weights, attraction/repulsion) would only appear
implicitly through the critic architecture, not explicitly in the generator update.

**Verdict:** Using $f$-divergence only for $\phi$ regularization (Section 14.2) preserves
the drifting field structure. Using it as the full objective (Section 14.3) turns
the framework into a structured $f$-GAN, losing the explicit drifting field.

---

## 15. Practical Implementation

### 15.1 Recommended approach: DV-regularized $\phi$ learning

Based on the analysis, the most principled choice is the Donsker-Varadhan (KL) bound
for $\phi$ regularization, with the standard drifting field for the generator.

```python
def compute_phi_loss_dv(phi, x_gen, y_pos, y_neg, tau, drift_fn, drift_kwargs):
    """
    Donsker-Varadhan regularized phi objective.

    Instead of max_phi ||V_phi||^2, we use:
    max_phi { E_p[Phi_phi/tau] - log E_q[exp(Phi_phi/tau)] }
    """
    # Compute features
    phi_x = phi(x_gen.detach())     # [B, phi_dim]
    phi_yp = phi(y_pos)             # [N, phi_dim]
    phi_yn = phi(y_neg.detach())    # [M, phi_dim]

    # Compute Phi(x) = LSE_tau(s(x, y_j)) - LSE_tau(s(x, z_k))
    # For y_pos points (sample from p):
    dist_pp = torch.cdist(phi_yp, phi_yp)  # [N, N]
    dist_pn = torch.cdist(phi_yp, phi_yn)  # [N, M]

    lse_pos_p = tau * torch.logsumexp(-dist_pp / tau, dim=1)  # [N]
    lse_neg_p = tau * torch.logsumexp(-dist_pn / tau, dim=1)  # [N]
    Phi_p = lse_pos_p - lse_neg_p   # [N] Phi evaluated at data points
    T_p = Phi_p / tau               # [N]

    # For z_k points (sample from q):
    dist_gp = torch.cdist(phi_x, phi_yp)   # [B, N]
    dist_gn = torch.cdist(phi_x, phi_yn)   # [B, M]

    lse_pos_g = tau * torch.logsumexp(-dist_gp / tau, dim=1)  # [B]
    lse_neg_g = tau * torch.logsumexp(-dist_gn / tau, dim=1)  # [B]
    Phi_g = lse_pos_g - lse_neg_g   # [B] Phi evaluated at generated points
    T_g = Phi_g / tau               # [B]

    # DV bound: E_p[T] - log E_q[exp(T)]
    E_p_T = T_p.mean()
    log_E_q_expT = torch.logsumexp(T_g, dim=0) - math.log(T_g.shape[0])

    L_DV = E_p_T - log_E_q_expT

    # We MAXIMIZE L_DV over phi, so return negative for minimization
    return -L_DV


def compute_phi_loss_js(phi, x_gen, y_pos, y_neg, tau, drift_fn, drift_kwargs):
    """
    Jensen-Shannon regularized phi objective.

    max_phi { E_p[Phi_phi/tau] + E_q[log(2 - exp(Phi_phi/tau))] }

    Note: The barrier at log 2 prevents the Prop 4 exploit.
    """
    # [Same feature computation as above]
    phi_x = phi(x_gen.detach())
    phi_yp = phi(y_pos)
    phi_yn = phi(y_neg.detach())

    dist_pp = torch.cdist(phi_yp, phi_yp)
    dist_pn = torch.cdist(phi_yp, phi_yn)

    lse_pos_p = tau * torch.logsumexp(-dist_pp / tau, dim=1)
    lse_neg_p = tau * torch.logsumexp(-dist_pn / tau, dim=1)
    Phi_p = lse_pos_p - lse_neg_p
    T_p = Phi_p / tau

    dist_gp = torch.cdist(phi_x, phi_yp)
    dist_gn = torch.cdist(phi_x, phi_yn)

    lse_pos_g = tau * torch.logsumexp(-dist_gp / tau, dim=1)
    lse_neg_g = tau * torch.logsumexp(-dist_gn / tau, dim=1)
    Phi_g = lse_pos_g - lse_neg_g
    T_g = Phi_g / tau

    # JS: E_p[T] + E_q[log(2 - exp(T))]
    # Clamp T_g to be safely below log 2
    T_g_clamped = torch.clamp(T_g, max=math.log(2) - 1e-6)

    E_p_T = T_p.mean()
    E_q_barrier = torch.log(2.0 - torch.exp(T_g_clamped)).mean()

    L_JS = E_p_T + E_q_barrier

    return -L_JS


def train_step_f_divergence(
    gen, phi, optimizer_gen, optimizer_phi,
    real_data, noise_dim, batch_size, n_pos, tau,
    f_divergence='dv',  # 'dv' or 'js'
    phi_iters=5,
    drift_fn=None, drift_kwargs=None,
    device='cuda'
):
    """
    Single training step with f-divergence regularized phi.

    1. Update phi by maximizing L_f(phi) for phi_iters steps
    2. Compute drifting field V using the updated phi
    3. Update generator to minimize ||V||^2
    """
    # --- Step 1: Update phi ---
    for _ in range(phi_iters):
        eps = torch.randn(batch_size, noise_dim, device=device)
        with torch.no_grad():
            x_gen = gen(eps)

        idx = torch.randint(0, len(real_data), (n_pos,))
        y_pos = real_data[idx]
        y_neg = x_gen  # negative samples = generated samples

        if f_divergence == 'dv':
            phi_loss = compute_phi_loss_dv(
                phi, x_gen, y_pos, y_neg, tau, drift_fn, drift_kwargs
            )
        elif f_divergence == 'js':
            phi_loss = compute_phi_loss_js(
                phi, x_gen, y_pos, y_neg, tau, drift_fn, drift_kwargs
            )

        optimizer_phi.zero_grad()
        phi_loss.backward()
        torch.nn.utils.clip_grad_norm_(phi.parameters(), max_norm=1.0)
        optimizer_phi.step()

    # --- Step 2: Compute drifting field in phi-space ---
    eps = torch.randn(batch_size, noise_dim, device=device)
    x_gen = gen(eps)

    idx = torch.randint(0, len(real_data), (n_pos,))
    y_pos = real_data[idx]

    with torch.no_grad():
        phi_x = phi(x_gen.detach())
        phi_yp = phi(y_pos)
        phi_yn = phi(x_gen.detach())  # negative = generated
        V = drift_fn(phi_x, phi_yp, phi_yn, **drift_kwargs)
        target = (phi_x + V).detach()

    # --- Step 3: Generator update ---
    loss = ((phi(x_gen) - target) ** 2).mean()

    optimizer_gen.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(gen.parameters(), max_norm=1.0)
    optimizer_gen.step()

    return loss.item(), phi_loss.item()
```

### 15.2 Notes on the implementation

1. **The $\phi$ objective replaces $\|V\|^2$**: Instead of the unbounded $\max_\phi \|V_\phi\|^2$,
   we use $\max_\phi L_f(\phi)$, which is bounded by $D_f(p \| q)$.

2. **The generator objective is unchanged**: The generator still follows the drifting
   field. Only the $\phi$ learning is regularized.

3. **Gradient stabilization**: For the DV bound, the term $\log \mathbb{E}_q[\exp(T)]$ can have
   high variance. Stabilization techniques from the MINE literature (Belghazi et al., 2018)
   may be needed:
   - Exponential moving average of the partition function
   - Clipping $T$ values to prevent overflow
   - Using the biased but lower-variance estimator

4. **JS barrier clamp**: For the JS variant, $T_g$ must be clamped below $\log 2$ to
   avoid numerical issues. The clamp introduces a bias but prevents NaN.

---

## 16. Critical Assessment

### 16.1 What works

1. **The conceptual framework is sound**: $f$-divergence variational representations
   provide a principled way to bound the critic optimization, which is exactly what
   the drifting field framework needs when $\phi$ is learned.

2. **The KL/DV connection is deep**: The fact that KL is the unique $f$-divergence
   where both inner and outer regularization use the same convex conjugate (the
   log-partition function / $\operatorname{LSE}$) is a genuine mathematical insight. It confirms that
   the entropy regularization in the drifting field is not ad hoc but part of a
   coherent exponential family structure.

3. **JS provides hard bounds**: The Jensen-Shannon barrier at $\log 2$ completely
   prevents the Prop 4 exploit, which is a strong theoretical guarantee.

4. **Collapse immunity**: Both KL/DV and JS objectives have $\phi$ = constant as a
   saddle point (not a maximum), so the optimization naturally escapes collapse.

### 16.2 What doesn't work

1. **The "one principle" goal is only achievable with KL, which doesn't solve the
   boundedness problem.** The KL/DV objective still grows as $\log N$ with sample size.
   It provides exponential penalty against extreme values of the critic but does not
   prevent the $\log N$ growth from data collapse.

2. **JS solves boundedness but is "two principles."** The JS barrier is a different
   convex function from the inner entropy, so using JS means accepting two separate
   regularization mechanisms (entropy for weights, log barrier for features).

3. **The $f$-divergence operates on $\phi$, not on $V$.** The generator still follows the
   drifting field, which is $V$ = attraction - repulsion. The $f$-divergence only
   regularizes how $\phi$ is learned. So even with a well-regularized $\phi$, the drifting
   field structure is unchanged.

4. **Empirical $f$-divergences between non-overlapping distributions are problematic.**
   In early training when $q$ is far from $p$, the empirical distributions have disjoint
   support, and many $f$-divergences are infinite or ill-defined. This is a well-known
   issue in $f$-GAN training and requires smoothing tricks.

### 16.3 The honest verdict

**Direction 4 provides a theoretically elegant framework but does not fully solve
the problem.** The core tension is:

- "One principle" (KL) gives unbounded $\max_\phi L_{\mathrm{DV}} \sim \log N$
- "Two principles" (JS or KL + penalty) give bounded objectives but sacrifice the
  aesthetic unification
- The $f$-divergence regularizes $\phi$ learning but doesn't change the drifting field
  itself

The most practical outcome is: **use the DV bound (or JS) as the $\phi$ objective instead
of $\|V\|^2$**, accepting that this is a pragmatic regularization rather than a
fundamental unification.

### 16.4 Comparison with other directions

- **Direction 3 (DV bound directly)**: This is the KL case of Direction 4. The analysis
  here shows it's the unique "one principle" choice but doesn't solve boundedness.

- **The L2 normalization heuristic**: Normalizing $\phi$ outputs to the unit sphere is a
  simple alternative that caps $\|s_\phi\| \leq 2$ and hence bounds $\Phi$. It's less
  principled than the $f$-divergence approach but easier to implement and equally effective
  in practice (as shown in the experiments).

- **Spectral normalization**: Another practical alternative that controls the Lipschitz
  constant of $\phi$, providing implicit regularization without changing the objective.

---

## 17. Open Questions

1. **Can the structured critic achieve the supremum?** The critic $T_\phi$ has the form
   $(\operatorname{LSE} - \operatorname{LSE})/\tau$, which is a specific functional class. Is this class rich enough
   to approximate the optimal $T^* = f'(p/q)$?

2. **What is the effective sample complexity?** The $f$-divergence estimation from finite
   samples has known bias-variance tradeoffs. How do these interact with the
   structured critic?

3. **Can we interpolate between KL and JS?** The $\alpha$-divergence family interpolates
   between KL ($\alpha \to 1$) and $\chi^2$ ($\alpha = 2$). Is there an $\alpha$ that gives
   both "approximately one principle" and "approximately bounded"?

4. **What about Wasserstein distance?** The Wasserstein distance uses the Kantorovich-
   Rubinstein duality $W_1(p, q) = \sup_{\|T\|_{\text{Lip}} \leq 1} \mathbb{E}_p[T] - \mathbb{E}_q[T]$, which
   regularizes through a Lipschitz constraint rather than a convex conjugate. This is
   a fundamentally different regularization mechanism. Could the Lipschitz constraint
   be combined with the entropy-regularized critic?

5. **The generator-critic interaction**: In the min-max formulation (Section 14.3),
   does the structured critic create training dynamics that are more or less stable
   than standard $f$-GANs?

---

## 18. Summary

### Main findings:

1. **The $f$-divergence variational formula provides a natural framework for regularizing
   the learned feature map $\phi$** in the drifting field. The convex conjugate $f^*$ acts
   as a penalty that can prevent unbounded growth of the selection potential $\Phi_\phi$.

2. **KL divergence is the unique choice where both inner (softmax) and outer ($f^*$)
   regularization arise from the same convex conjugate** (the conjugate of negative
   entropy). This makes KL the canonical "one principle" choice.

3. **However, even with KL, the empirical objective grows as $\log N$.** The exponential
   penalty $\exp(\Phi/\tau)$ is strong but not strong enough to fully counteract the
   Prop 4 data-collapse exploit for large sample sizes.

4. **Jensen-Shannon provides complete boundedness** (hard barrier at $\log 2$) but uses
   a different convex function than the inner entropy, making it "two principles."

5. **The most practical recommendation** is to use the Donsker-Varadhan bound as the
   $\phi$ objective instead of $\|V\|^2$, combined with L2 normalization of $\phi$ outputs
   as a safety net. This provides principled regularization (from KL theory) with
   practical robustness (from normalization).

### The deeper lesson:

The search for "one principle" led us to a fundamental insight: **the entropy
regularization in the drifting field and the exponential penalty in the KL divergence
are the same mathematical object** (the convex conjugate of negative entropy), applied
at different levels. This is not a coincidence but reflects the exponential family
structure underlying the entire framework. The drifting field, softmax weights, log-sum-exp
potentials, and KL divergence are all manifestations of the same exponential family
duality.

This insight, while aesthetically satisfying, does not fully resolve the practical
problem of boundedness. The tension between "one principle" and "bounded objective"
appears to be fundamental: the only $f$ where both levels use the same conjugate (KL)
is also the one where the penalty is too weak for finite-sample boundedness.
