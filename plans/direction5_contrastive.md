# Direction 5: Contrastive Log-Ratio with Joint Softmax Partition

## Complete Mathematical Derivation

---

## 0. Motivation and Setup

### The Problem

In the drifting models framework (Deng et al., 2026), we have:
- A generator $f_\theta$ mapping noise $\epsilon$ to samples $x = f_\theta(\epsilon) \sim q_\theta$
- Data samples $\{y_j\}_{j=1}^N \sim p_{\text{data}}$, generated samples $\{z_k\}_{k=1}^M \sim q_\theta$
- Similarity $s(x,y) = -\|x - y\|$

The **selection potential** is:

$$\Phi(x) = \operatorname{LSE}_\tau(\{s(x,y_j)\}) - \operatorname{LSE}_\tau(\{s(x,z_k)\})$$

where $\operatorname{LSE}_\tau(a_1,\ldots,a_n) = \tau \cdot \log\bigl(\sum_i \exp(a_i / \tau)\bigr)$.

When we introduce a learned feature map $\phi$ and define $s_\phi(x,y) = -\|\phi(x) - \phi(y)\|$, the potential $\Phi_\phi(x)$ becomes **unbounded** under maximization over $\phi$:

- **Proposition 4 exploit**: Set $\phi(x) = \phi(y_j) = 0$ and $\phi(z_k) \to \infty$. Then:
  - $\operatorname{LSE}_\tau(\{s_\phi(x,y_j)\}) = \tau \cdot \log(N \cdot \exp(0)) = \tau \cdot \log N$
  - $\operatorname{LSE}_\tau(\{s_\phi(x,z_k)\}) \to -\infty$ (or finite if $x$ is among the $z_k$)
  - $\max_\phi \Phi_\phi(x)$ grows as $\tau \cdot \log N$, unbounded with $N$

- **$\max_\phi \|V_\phi\|^2$ is unbounded**: $\phi$ can scale arbitrarily, amplifying the field.

The current fix is to L2-normalize the outputs of $\phi$, but this is a heuristic constraint.

### The Goal

Find a single formulation where entropy regularization simultaneously yields:
1. Softmax weights (sample selection, as in the standard drifting field)
2. A bounded optimization landscape over $\phi$ (no normalization constraint needed)

### Key Idea

The current formulation uses **two separate** partition functions---one over data $\{y_j\}$ and one over generated $\{z_k\}$. The Proposition 4 exploit works precisely because these are decoupled: making $s(x,z_k) \to -\infty$ pushes the negative $\operatorname{LSE}$ to $-\infty$ without affecting the positive $\operatorname{LSE}$.

**What if we use a single joint partition function over all candidates?**

---

## 1. The Contrastive Loss: Precise Definition

### 1.1 Setting

Fix a query point $x$ (a generated sample). We have:
- $N$ positive candidates (data): $y_1, \ldots, y_N \sim p_{\text{data}}$
- $M$ negative candidates (generated): $z_1, \ldots, z_M \sim q_\theta$
- A learned similarity: $s_\phi(x, c)$ for any candidate $c$
- Temperature parameter: $\tau > 0$

### 1.2 Joint Softmax Distribution

Define a categorical distribution over all $N + M$ candidates:

$$p_\phi(c \mid x) = \exp(s_\phi(x, c) / \tau) \;/\; Z_\phi(x)$$

where the **joint** partition function is:

$$Z_\phi(x) = \sum_{j=1}^N \exp(s_\phi(x, y_j) / \tau) + \sum_{k=1}^M \exp(s_\phi(x, z_k) / \tau)$$

This is a single softmax over the union $\{y_1, \ldots, y_N, z_1, \ldots, z_M\}$.

### 1.3 Contrastive Loss for a Single Query

The contrastive loss for query $x$ measures how well we can identify the data points among all candidates:

$$L_\phi(x) = \frac{1}{N} \sum_{j=1}^N \log p_\phi(y_j \mid x)$$

Expanding:

$$L_\phi(x) = \frac{1}{N} \sum_{j=1}^N \bigl[ s_\phi(x, y_j) / \tau \;-\; \log Z_\phi(x) \bigr]$$

$$= \frac{1}{N} \sum_{j=1}^N s_\phi(x, y_j) / \tau \;-\; \log Z_\phi(x)$$

$$= S_{\text{pos}}(x) / \tau \;-\; \log Z_\phi(x)$$

where $S_{\text{pos}}(x) = \frac{1}{N} \sum_j s_\phi(x, y_j)$ is the average similarity to data.

### 1.4 Full Objective

The full objective averages over generated queries:

$$L_\phi = \mathbb{E}_{x \sim q_\theta}[ L_\phi(x) ]$$

In practice, with a batch of generated samples $\{x_i\}_{i=1}^B$:

$$L_\phi \approx \frac{1}{B} \sum_{i=1}^B L_\phi(x_i)$$

The **$\phi$-objective** is:

$$\max_\phi \; L_\phi$$

This asks: find features $\phi$ that best discriminate real from generated samples.

### 1.5 Connection to InfoNCE

This is precisely the **supervised InfoNCE** (or multi-positive contrastive) loss. When $N = 1$ (a single positive), it reduces to the standard InfoNCE:

$$L_\phi(x) = \log\!\left[ \frac{\exp(s_\phi(x, y_1)/\tau)}{\exp(s_\phi(x, y_1)/\tau) + \sum_k \exp(s_\phi(x, z_k)/\tau)} \right]$$

which is the loss used in SimCLR, CLIP, and related methods.

---

## 2. Connection to Entropy Regularization

### 2.1 The LSE Variational Formula

The LogSumExp has a well-known variational characterization. For values $a_1, \ldots, a_n$:

$$\tau \cdot \log\!\left( \sum_{i=1}^n \exp(a_i / \tau) \right) = \max_{w \in \Delta_n} \left[ \sum_i w_i a_i + \tau H(w) \right]$$

where $\Delta_n$ is the probability simplex and $H(w) = -\sum_i w_i \log w_i$ is the Shannon entropy.

The maximizer is:

$$w_i^* = \exp(a_i / \tau) \;/\; \sum_j \exp(a_j / \tau) \quad (\text{softmax})$$

### 2.2 Single vs. Dual Partition

**Current formulation (two separate partitions):**

$$\Phi(x) = \operatorname{LSE}_\tau(\{s(x,y_j)\}) - \operatorname{LSE}_\tau(\{s(x,z_k)\})$$

$$= \max_{w^+ \in \Delta_N} \left[\sum_j w^+_j s(x,y_j) + \tau H(w^+)\right] - \max_{w^- \in \Delta_M} \left[\sum_k w^-_k s(x,z_k) + \tau H(w^-)\right]$$

Here, the positive and negative weights are optimized **independently**. The positive partition function only sees data points; the negative partition function only sees generated points.

**Contrastive formulation (single joint partition):**

The log-partition function is:

$$\log Z_\phi(x) = \tau^{-1} \cdot \operatorname{LSE}_\tau(\{s_\phi(x,y_j)\} \cup \{s_\phi(x,z_k)\})$$

Using the variational characterization with the combined set of $N + M$ values:

$$\tau \cdot \log Z_\phi(x) = \max_{w \in \Delta_{N+M}} \left[ \sum_j w_j s(x,y_j) + \sum_k w_{N+k} s(x,z_k) + \tau H(w) \right]$$

The key structural difference: in the joint formulation, the **same simplex constraint** governs both positive and negative weights. Increasing the weight on positives necessarily decreases the weight on negatives, and vice versa. This coupling is what prevents the Proposition 4 exploit.

### 2.3 Decomposing the Contrastive Loss

Write the contrastive loss as:

$$L_\phi(x) = \frac{1}{N} \sum_j s_\phi(x, y_j) / \tau \;-\; \log Z_\phi(x)$$

The second term is $(1/\tau)$ times a single $\operatorname{LSE}$ over the combined set. So:

$$L_\phi(x) = \frac{1}{N} \sum_j s_\phi(x, y_j) / \tau \;-\; (1/\tau) \cdot \operatorname{LSE}_\tau(\{\text{all similarities}\})$$

Compare with the standard potential:

$$\Phi(x) / \tau = (1/\tau) \cdot \operatorname{LSE}_\tau(\{s(x,y_j)\}) \;-\; (1/\tau) \cdot \operatorname{LSE}_\tau(\{s(x,z_k)\})$$

The contrastive loss replaces the positive $\operatorname{LSE}$ with a **simple average** of positive similarities (no entropy bonus for positive weight diversity), and replaces the negative $\operatorname{LSE}$ with a **joint $\operatorname{LSE}$ over all candidates** (entropy regularization over the combined set).

### 2.4 Alternative Decomposition via the Standard Potential

We can relate $L_\phi(x)$ to $\Phi(x)$ as follows. Define:

$$Z_+(x) = \sum_j \exp(s_\phi(x, y_j) / \tau) \quad \text{(positive sub-partition)}$$

$$Z_-(x) = \sum_k \exp(s_\phi(x, z_k) / \tau) \quad \text{(negative sub-partition)}$$

$$Z(x) = Z_+(x) + Z_-(x) \quad \text{(joint partition)}$$

Then:

$$\log p_\phi(y_j \mid x) = s_\phi(x, y_j) / \tau - \log Z(x)$$

$$= s_\phi(x, y_j) / \tau - \log Z_+(x) - \log(1 + Z_-(x)/Z_+(x))$$

$$= [s_\phi(x, y_j) / \tau - \log Z_+(x)] - \log(1 + \exp(\log Z_- - \log Z_+))$$

The first bracket is $\log \operatorname{softmax}_j$ within the positive set. The second term involves:

$$\log Z_+ - \log Z_- = (1/\tau) \cdot [\operatorname{LSE}_\tau(\{s(x,y)\}) - \operatorname{LSE}_\tau(\{s(x,z)\})] = \Phi(x) / \tau$$

So:

$$\log p_\phi(y_j \mid x) = \log w^+_j \;-\; \log(1 + \exp(-\Phi(x)/\tau))$$

where $w^+_j = \operatorname{softmax}_j$ over positives only. Therefore:

$$L_\phi(x) = \frac{1}{N} \sum_j \log w^+_j \;-\; \log(1 + \exp(-\Phi(x)/\tau))$$

The first term is the negative entropy of the positive softmax weights (a measure of how concentrated they are). The second term is a **sigmoid-shaped** function of $\Phi(x)/\tau$:

$$-\log(1 + \exp(-u)) = \log \sigma(u) \quad \text{where } \sigma \text{ is the logistic sigmoid}$$

So:

$$L_\phi(x) = \frac{1}{N} \sum_j \log w^+_j \;+\; \log \sigma(\Phi(x) / \tau)$$

**Interpretation**: The contrastive loss decomposes into:
1. A term encouraging the positive weights to be non-degenerate (entropy of $w^+$)
2. A sigmoid-compressed version of the standard potential $\Phi(x)$

The sigmoid compression is the key: it maps the potentially unbounded $\Phi(x)$ into $[-\log 2, 0]$, providing the boundedness we seek.

---

## 3. Proof of Boundedness

### 3.1 Pointwise Bounds

**Proposition (Boundedness).** For any feature map $\phi$, any query $x$, and any candidates $\{y_j\}$, $\{z_k\}$:

$$-\log(N + M) \le L_\phi(x) \le 0$$

**Proof.** Since $p_\phi(y_j \mid x)$ is a probability over $N + M$ outcomes:

$$0 < p_\phi(y_j \mid x) \le 1$$

Therefore:

$$-\log(N + M) \le \log p_\phi(y_j \mid x) \le 0$$

(The lower bound: in the worst case, $p_\phi(y_j \mid x) = 1/(N+M)$, achieved when all similarities are equal. The lower bound cannot be tighter because we could have $N + M - 1$ candidates with much higher similarity.)

Wait---actually the minimum of $\log p_\phi(y_j \mid x)$ requires more care. We have:

$$p_\phi(y_j \mid x) = \frac{\exp(s_\phi(x,y_j)/\tau)}{Z(x)} \ge \frac{\exp(s_\phi(x,y_j)/\tau)}{(N+M) \cdot \max_c \exp(s_\phi(x,c)/\tau)}$$

In the worst case, $s_\phi(x, y_j)$ is the minimum similarity and all other $N+M-1$ candidates have the maximum similarity. Then:

$$p_\phi(y_j \mid x) = \frac{\exp(s_{\min}/\tau)}{\exp(s_{\min}/\tau) + (N+M-1)\exp(s_{\max}/\tau)} \to 0 \text{ as } (s_{\max} - s_{\min})/\tau \to \infty$$

So individual $\log p_\phi(y_j \mid x)$ can be arbitrarily negative. However:

**Key constraint**: Since $p_\phi$ is a distribution over $N + M$ outcomes, by Jensen's inequality on the concave function $\log$:

$$\frac{1}{N} \sum_j \log p_\phi(y_j \mid x) \le \log\!\left( \frac{1}{N} \sum_j p_\phi(y_j \mid x) \right) = \log( P_+(x) / N )$$

where $P_+(x) = \sum_j p_\phi(y_j \mid x) \le 1$ is the total probability mass on positives.

Hmm, this doesn't directly give us a simple lower bound on the average. Let me reconsider.

**Corrected lower bound on individual terms:**

$$p_\phi(y_j \mid x) \ge 0 \quad \text{(strictly positive)}$$

The tightest universal lower bound on $L_\phi(x) = \frac{1}{N} \sum_j \log p_\phi(y_j \mid x)$:

Using the AM-GM inequality in reverse is not helpful. Instead, note that by the constraint $\sum_j p_\phi(y_j|x) + \sum_k p_\phi(z_k|x) = 1$, we have $\sum_j p_\phi(y_j|x) \le 1$, so at least one $j$ has $p_\phi(y_j|x) \le 1/N$. But we need a lower bound.

**Actually, no universal finite lower bound exists for individual terms.** If $s_\phi(x,y_j) \ll s_\phi(x,z_k)$ for all $j,k$, then each $p_\phi(y_j|x) \to 0$ and $\log p_\phi(y_j|x) \to -\infty$.

**But $L_\phi$ is still bounded from below!** Here is the correct argument:

For any distribution $p$ over $N + M$ items where $p_j = p_\phi(y_j|x)$:

$$L_\phi(x) = \frac{1}{N} \sum_{j=1}^N \log p_j$$

Each $p_j > 0$ and $\sum_{j=1}^N p_j + \sum_{k=1}^M p_k = 1$. We need to minimize $\frac{1}{N} \sum_j \log p_j$ subject to these constraints. By Lagrange multipliers, the minimum of $\sum_j \log p_j$ subject to $\sum_j p_j = P$ (fixed total positive mass) is achieved when all $p_j$ are equal: $p_j = P/N$, giving $\sum_j \log p_j = N \log(P/N)$. Then minimizing over $P \in (0,1]$:

$$\min_{P \in (0,1]} N \log(P/N) = \lim_{P \to 0} N \log(P/N) = -\infty$$

So formally, **$L_\phi(x)$ has no finite lower bound for a fixed $x$ and arbitrary $\phi$**. However:

**The crucial point is the behavior under optimization over $\phi$.** While for any fixed $\phi$, $L_\phi(x)$ is finite (since $\exp(s_\phi/\tau) > 0$ always), the question is: can $\max_\phi L_\phi$ be $+\infty$?

### 3.2 Upper Bound (the important direction)

**Proposition (Upper Boundedness of $\max_\phi$).** For any query $x$ and candidates:

$$\max_\phi L_\phi(x) \le 0$$

**Proof.** This is immediate: $\log p_\phi(y_j \mid x) \le 0$ for all $j$, so $L_\phi(x) \le 0$. Equality requires $p_\phi(y_j \mid x) = 1$ for all $j$ simultaneously, which is impossible when $N > 1$ (since probabilities sum to 1). For $N \ge 2$:

$$\max_\phi L_\phi(x) \le \frac{1}{N} \cdot [0 + (N-1) \cdot (-\infty)] \ldots$$

No, this reasoning is wrong. Let me be more careful.

To maximize $L_\phi(x)$, we want to maximize $\sum_j \log p_\phi(y_j|x)$. Since $\{p_\phi(y_j|x)\}$ are $N$ of the $N+M$ probabilities, and the probabilities sum to 1, we want the positive probabilities to be as large as possible. The maximum of $\sum_j \log p_j$ subject to $\sum_j p_j \le 1$ and $p_j > 0$ is achieved by making each $p_j$ as large as possible. By AM-GM or Lagrange multipliers, the maximum of $\sum_j \log p_j$ subject to $\sum_j p_j = P$ is achieved when $p_j = P/N$, giving $N \log(P/N)$. Maximizing over $P \le 1$: set $P = 1$, giving $N \log(1/N) = -N \log N$.

Wait, that is a MINIMUM not a maximum. Let me redo this.

**Corrected optimization.** We want to maximize $\frac{1}{N} \sum_j \log p_j$ where $p_1,\ldots,p_N > 0$, $p_{N+1},\ldots,p_{N+M} > 0$, and $\sum_{i=1}^{N+M} p_i = 1$.

By concavity of $\log$, for fixed total $P = \sum_j p_j$, the function $\frac{1}{N} \sum_j \log p_j$ is maximized by spreading mass equally: $p_j = P/N$, giving $\log(P/N)$. This is increasing in $P$. So maximize $P$, i.e., set $P \to 1$ (driving the negative masses $p_{N+k} \to 0$). The supremum is $\log(1/N)$...

No wait. If $p_j = P/N$ for all $j$:

$$\frac{1}{N} \cdot \sum_j \log(P/N) = \frac{1}{N} \cdot N \cdot \log(P/N) = \log(P/N)$$

Maximizing over $P \in (0,1]$: set $P = 1$, giving $\log(1/N)$.

Hmm, that can't be right either. Let me reconsider.

If we can make $P = \sum_j p_j$ arbitrarily close to 1, with $p_j = 1/N$ for each $j$, then $L_\phi(x) \to \log(1/N)$. But can we do better by making the $p_j$ non-uniform? No: for fixed $P$, the maximum of $\sum_j \log p_j$ (equivalently, $\frac{1}{N} \sum_j \log p_j$) is at $p_j = P/N$ by concavity of $\log$.

Wait, I need to re-examine. With $p_j = P/N$:

$$\frac{1}{N} \sum_j \log p_j = \log(P/N)$$

With $P = 1$: $\frac{1}{N} \sum_j \log(1/N) = \log(1/N) = -\log N$.

Can we do better by making $p_j$ non-uniform? Consider $N = 2$, $p_1 = 1 - \epsilon$, $p_2 = \epsilon$. Then:

$$\frac{1}{2}[\log(1-\epsilon) + \log(\epsilon)] \to -\infty \text{ as } \epsilon \to 0$$

So non-uniform is WORSE. The maximum of $\frac{1}{N} \sum_j \log p_j$ over $p_j > 0$ with $\sum_j p_j \le 1$ is indeed $\log(P/N)$ with $P$ as large as possible.

**But can $P$ actually reach 1?** In the softmax model, $p_j = \exp(s_j/\tau) / Z$ where $Z = \sum$ of all exponentials. We have $P = \sum_j \exp(s_\phi(x,y_j)/\tau) / Z$. To make $P \to 1$, we need the positive similarities to dominate: $s_\phi(x,y_j)/\tau \gg s_\phi(x,z_k)/\tau$ for all $j, k$.

Can $\phi$ achieve this? Set $\phi$ to map $x$ and all $y_j$ to the same point, and all $z_k$ to a distant point. Then $s_\phi(x,y_j) = 0$ and $s_\phi(x,z_k) = -t$ for large $t$. Then:

$$P = N / (N + M \cdot \exp(-t/\tau)) \to N/N = 1 \text{ as } t \to \infty$$

$$p_j = 1 / (N + M \cdot \exp(-t/\tau)) \to 1/N$$

So $L_\phi(x) \to \log(1/N) = -\log N$.

**Can we do even better than $-\log N$?** To get $L_\phi(x) > -\log N$, we would need at least one $p_j > 1/N$ while keeping the average of $\log p_j$ above $-\log N$. But with $P \to 1$ and the constraint that all $p_j$ sum to $P$, making any $p_j > P/N = 1/N$ means making some other $p_{j'} < 1/N$, which hurts the average (by concavity of $\log$). So **$-\log N$ is the supremum**.

**Proposition (Tight Bounds).** For any $\phi$ and query $x$:

$$L_\phi(x) < -\log N + \log(N/(N+M)) \ldots$$

Actually, let me just state the clean result:

**Proposition.** $\sup_\phi L_\phi(x) = -\log N$ (not attained, but approachable arbitrarily closely).

More precisely: the supremum over all possible probability vectors $(p_1,\ldots,p_{N+M})$ summing to 1 of $\frac{1}{N} \sum_{j=1}^N \log p_j$ equals 0, achieved in the limit as one $p_j \to 1$. But wait:

If $N = 1$, we can have $p_1 \to 1$, giving $L \to 0$.
If $N \ge 2$, we need all $p_1,\ldots,p_N$ to be simultaneously large, constrained by $\sum \le 1$.

**Case $N = 1$**: $\sup L = \sup \log p_1 = 0$ (as $p_1 \to 1$).

**Case $N \ge 2$**: By the constraint $\sum_j p_j \le 1$:

$$\frac{1}{N} \sum_j \log p_j \le \frac{1}{N} \sum_j \log\!\left(1 - \sum_{j' \ne j} p_{j'}\right)$$

This is getting complicated. Let me use a cleaner approach.

**Clean statement**: $L_\phi(x) = \frac{1}{N} \sum_j \log p_j$ where $p_j > 0$ and $\sum_{i=1}^{N+M} p_i = 1$.

The maximum of $\frac{1}{N} \sum_{j=1}^N \log p_j$ subject to $\sum_{i=1}^{N+M} p_i = 1$ and all $p_i \ge 0$ is obtained by setting $p_{N+1} = \cdots = p_{N+M} = 0$ (or approaching 0), giving $\sum_{j=1}^N p_j = 1$. Then the maximum of $\frac{1}{N} \sum_j \log p_j$ subject to $\sum_j p_j = 1$ is by AM-GM:

$$\frac{1}{N} \sum_j \log p_j \le \log\!\left(\frac{1}{N} \sum_j p_j\right) = \log(1/N) = -\log N$$

with equality when $p_j = 1/N$ for all $j$.

Wait! By Jensen's inequality on the CONCAVE function $\log$:

$$\frac{1}{N} \sum_j \log p_j \le \log\!\left(\frac{1}{N} \sum_j p_j\right) = \log(P/N)$$

where $P = \sum_j p_j$. This gives $L_\phi(x) \le \log(P/N) \le \log(1/N) = -\log N$ when $P \le 1$.

**BUT** the Jensen bound goes the wrong way for what I claimed. Let me re-examine.

Jensen for concave $f$: $\frac{1}{N} \sum f(p_j) \le f\!\left(\frac{1}{N} \sum p_j\right)$.

So $\frac{1}{N} \sum \log p_j \le \log\!\left(\frac{1}{N} \sum p_j\right) = \log(P/N)$.

With $P \le 1$: $\log(P/N) \le \log(1/N) = -\log N$.

Equality in Jensen when all $p_j$ are equal: $p_j = P/N$.
Equality in $P \le 1$ when $P = 1$, i.e., all negative mass is zero.

So: **$\max L_\phi(x) = -\log N$**, achieved (in the limit) when $p_j = 1/N$ for all $j$ and $p_k \to 0$ for negatives.

Hmm wait, $-\log N$ means that as $N$ grows, the maximum becomes more negative. That seems wrong---let me sanity check with $N = 1$:

$N = 1$: $\max L = \max \log p_1$ with $p_1 \le 1$. Maximum is 0. But $-\log 1 = 0$. Consistent.

$N = 2$: $\max \frac{1}{2}(\log p_1 + \log p_2)$ with $p_1 + p_2 \le 1$. Set $p_1 = p_2 = 1/2$: $\frac{1}{2}(\log(1/2) + \log(1/2)) = \log(1/2) = -\log 2$. Consistent.

So **the supremum of $L_\phi$ over all $\phi$ is $-\log N$**.

This is actually very important: the Proposition 4 exploit achieves $\sup_\phi L_\phi = -\log N$, which is EXACTLY the theoretical maximum! The exploit does not "break" anything---it simply reaches the natural ceiling. And $-\log N$ is bounded for any fixed $N$.

### 3.3 Summary of Boundedness

**Theorem.** For any feature map $\phi$, any query distribution $q$, and any $N$ data / $M$ generated candidates:

$$-\infty < L_\phi(x) < 0 \quad \text{for each } x \text{ (finite but can be very negative)}$$

$$\sup_\phi L_\phi(x) = -\log N \quad \text{for each } x \text{ (bounded, independent of } \phi \text{ complexity)}$$

$$\sup_\phi L_\phi = -\log N \quad \text{(the expected value inherits the bound)}$$

**Comparison with the standard potential:**

$$\sup_\phi \Phi_\phi(x) = +\infty \quad \text{(unbounded! this is the Prop 4 problem)}$$

$$\sup_\phi L_\phi(x) = -\log N \quad \text{(bounded!)}$$

The contrastive formulation resolves the unboundedness.

---

## 4. Detailed Analysis of the Proposition 4 Exploit

### 4.1 Setup

Consider the exploit: $\phi(x) = \phi(y_j) = 0$ for all $j$, and $\phi(z_k) = t \cdot e_1$ for $k \ge 2$ (with $z_1 = x$, the query point itself, at the origin).

Similarities:
- $s_\phi(x, y_j) = -\|\phi(x) - \phi(y_j)\| = -\|0 - 0\| = 0$ for all $j$
- $s_\phi(x, z_1) = -\|0 - 0\| = 0$ ($z_1$ is $x$ itself)
- $s_\phi(x, z_k) = -\|0 - t \cdot e_1\| = -t$ for $k \ge 2$

### 4.2 Partition Function

$$Z(x) = \sum_j \exp(0/\tau) + \exp(0/\tau) + \sum_{k=2}^M \exp(-t/\tau) = N + 1 + (M-1) \cdot \exp(-t/\tau)$$

### 4.3 Probabilities

$$p_\phi(y_j \mid x) = 1 / (N + 1 + (M-1) \cdot \exp(-t/\tau))$$

As $t \to \infty$:

$$p_\phi(y_j \mid x) \to 1 / (N + 1)$$

### 4.4 Contrastive Loss Under the Exploit

$$L_\phi(x) = \frac{1}{N} \cdot N \cdot \log(1/(N+1)) = -\log(N+1)$$

### 4.5 Comparison with the Maximum

The theoretical maximum is $-\log N$. The exploit achieves $-\log(N+1)$, which is worse (more negative) than the maximum. The gap is:

$$-\log N - (-\log(N+1)) = \log(N+1) - \log(N) = \log(1 + 1/N) \approx 1/N$$

This is small for large $N$ but nonzero. The exploit fails to reach the maximum because the query $x = z_1$ occupies one slot in the denominator with the same similarity as the positives, diluting the probability.

### 4.6 The True Maximum Exploit

To achieve the maximum $L_\phi = -\log N$, we need:
- $p_\phi(y_j \mid x) = 1/N$ for all $j$, hence $\sum_j p_\phi(y_j|x) = 1$
- $p_\phi(z_k \mid x) = 0$ for all $k$, hence all $z_k$ must have $-\infty$ similarity

This requires $\phi(z_k)$ to be far from $\phi(x)$ for ALL $z_k$, including $z_1 = x$. But $\phi(z_1) = \phi(x)$, so $s_\phi(x, z_1) = 0$, and $p_\phi(z_1 \mid x) > 0$ always. Therefore:

$$\text{The true maximum is strictly less than } -\log N \text{ when } x \text{ is one of the } z_k.$$

More precisely, if $x = z_1$, then:

$$\sup_\phi L_\phi(x) = -\log(N + 1)$$

because $z_1$ and $x$ always have similarity 0, acting as an extra "positive" in the denominator.

**In practice**, the query $x$ is freshly generated and is NOT one of the $z_k$ (which are a separate batch of negative samples). In that case, there is no self-referential constraint, and $\sup_\phi L_\phi(x) = -\log N$ is approachable.

### 4.7 Verdict on the Exploit

The Prop 4 exploit, which catastrophically breaks the standard $\Phi$ formulation (driving it to $+\infty$), achieves at most $-\log(N+1)$ here. This is:
- **Finite** (unlike $+\infty$ for the standard $\Phi$)
- **Close to the theoretical maximum** ($-\log N$), differing by $O(1/N)$
- **Not pathological**: at $-\log(N+1)$, the features have simply learned to distinguish generated from real samples, which is exactly what we want

The exploit is no longer an exploit---it is a legitimate near-optimal solution.

---

## 5. Deriving the Drifting Field from the Contrastive Loss

### 5.1 Gradient of the Log-Probability

For a single positive candidate $y_j$:

$$\nabla_x \log p_\phi(y_j \mid x) = \nabla_x \bigl[ s_\phi(x, y_j) / \tau \;-\; \log Z_\phi(x) \bigr]$$

The second term:

$$\nabla_x \log Z_\phi(x) = \frac{1}{Z} \left[ \sum_{j'} \exp(s_\phi(x,y_{j'})/\tau) \cdot \nabla_x s_\phi(x,y_{j'}) / \tau + \sum_k \exp(s_\phi(x,z_k)/\tau) \cdot \nabla_x s_\phi(x,z_k) / \tau \right]$$

$$= \frac{1}{\tau} \sum_c p_\phi(c|x) \cdot \nabla_x s_\phi(x, c)$$

where the sum is over all candidates $c \in \{y_1,\ldots,y_N, z_1,\ldots,z_M\}$.

Therefore:

$$\nabla_x \log p_\phi(y_j \mid x) = \frac{1}{\tau} \bigl[ \nabla_x s_\phi(x, y_j) \;-\; \sum_c p_\phi(c|x) \nabla_x s_\phi(x, c) \bigr]$$

### 5.2 Gradient of the Contrastive Loss

$$\nabla_x L_\phi(x) = \frac{1}{N} \sum_j \nabla_x \log p_\phi(y_j \mid x)$$

$$= \frac{1}{\tau} \left[ \frac{1}{N} \sum_j \nabla_x s_\phi(x, y_j) \;-\; \sum_c p_\phi(c|x) \nabla_x s_\phi(x, c) \right]$$

### 5.3 Specializing to $s_\phi(x,c) = -\|\phi(x) - \phi(c)\|$

With this similarity:

$$\nabla_x s_\phi(x, c) = -\nabla_x \|\phi(x) - \phi(c)\|$$

$$= -\frac{\phi(x) - \phi(c)}{\|\phi(x) - \phi(c)\|} \cdot J_\phi(x)^\top$$

$$= J_\phi(x)^\top \cdot \frac{\phi(c) - \phi(x)}{\|\phi(c) - \phi(x)\|}$$

where $J_\phi(x)$ is the Jacobian of $\phi$ at $x$ (shape: $\text{phi\_dim} \times \text{input\_dim}$).

For the identity feature map $\phi(x) = x$:

$$\nabla_x s(x, c) = (c - x) / \|c - x\|$$

So the drifting field becomes:

$$V_{\text{contrastive}}(x) = \nabla_x L(x) = \frac{1}{\tau} \left[ \frac{1}{N} \sum_j \frac{y_j - x}{\|y_j - x\|} \;-\; \sum_c p(c|x) \frac{c - x}{\|c - x\|} \right]$$

### 5.4 Attraction-Repulsion Decomposition

Split the second term into positive and negative candidates:

$$V(x) = \frac{1}{\tau} \left[ \frac{1}{N} \sum_j \frac{y_j - x}{\|y_j - x\|} - \sum_j p(y_j|x) \frac{y_j - x}{\|y_j - x\|} - \sum_k p(z_k|x) \frac{z_k - x}{\|z_k - x\|} \right]$$

$$= \frac{1}{\tau} \left[ \sum_j \left(\frac{1}{N} - p(y_j|x)\right) \frac{y_j - x}{\|y_j - x\|} - \sum_k p(z_k|x) \frac{z_k - x}{\|z_k - x\|} \right]$$

**Interpretation:**

1. **First term** (data points): Attraction toward $y_j$, weighted by $1/N - p(y_j|x)$.
   - If $p(y_j|x) < 1/N$: this data point is underrepresented in the softmax, so we attract MORE
   - If $p(y_j|x) > 1/N$: this data point is overrepresented, so we attract LESS (or even repel if $p(y_j|x) > 1/N$)

2. **Second term** (generated points): Pure repulsion from $z_k$, weighted by $p(z_k|x)$.
   - The closest generated neighbors (those with highest $p(z_k|x)$) produce the strongest repulsion

This naturally implements the drifting intuition: move toward underrepresented data, away from overrepresented generated samples.

### 5.5 Alternative Form: Explicit Softmax Weights

Define the joint softmax weights:

$$w_c = p_\phi(c \mid x) = \exp(s_\phi(x,c)/\tau) / Z_\phi(x)$$

Let $P_+ = \sum_j w_{y_j}$ (total weight on positives) and $P_- = \sum_k w_{z_k} = 1 - P_+$ (total weight on negatives).

Define normalized weights within each group:

$$w^+_j = w_{y_j} / P_+ \quad \text{(positive weights, sum to 1)}$$

$$w^-_k = w_{z_k} / P_- \quad \text{(negative weights, sum to 1)}$$

Then:

$$V(x) = \frac{1}{\tau} \left[ \sum_j (1/N - P_+ w^+_j)\, d_j \;-\; P_- \sum_k w^-_k\, d_k \right]$$

where $d_j = (y_j - x)/\|y_j - x\|$ and $d_k = (z_k - x)/\|z_k - x\|$ are unit displacement vectors.

When $P_+ \approx N/(N+M)$ (near equilibrium), the weights $1/N - P_+ w^+_j$ are small positive numbers for most $j$, and the field is weak. This makes sense: at equilibrium, the generator has matched the data.

---

## 6. Comparison with the Standard Drifting Field

### 6.1 Standard Field (Entropy-Regularized)

The standard drifting field from the current implementation:

$$V_{\text{standard}}(x) = \sum_j w^+_j \frac{y_j - x}{\|y_j - x\|} \;-\; \sum_k w^-_k \frac{z_k - x}{\|z_k - x\|}$$

where:

$$w^+_j = \operatorname{softmax}_\tau(-\|x - y_j\|) \text{ over } j = 1..N \quad \text{(separate partition)}$$

$$w^-_k = \operatorname{softmax}_\tau(-\|x - z_k\|) \text{ over } k = 1..M \quad \text{(separate partition)}$$

### 6.2 Contrastive Field

$$V_{\text{contrastive}}(x) = \frac{1}{\tau} \left[ \frac{1}{N} \sum_j d_j \;-\; \sum_c p(c|x)\, d_c \right]$$

where $p(c|x)$ uses the JOINT softmax over all $N+M$ candidates.

### 6.3 When Do They Agree?

**Regime 1: Well-separated data and generated samples.** When the data and generated samples occupy distinct regions:
- In the standard field: $w^+_j$ concentrates on the nearest data point, $w^-_k$ on the nearest generated point.
- In the contrastive field: $p(y_j|x)$ concentrates on the nearest data point (if it's closer than any $z_k$), and $p(z_k|x)$ concentrates on the nearest generated point.

The qualitative behavior is similar: attraction to nearest data, repulsion from nearest generated.

**Regime 2: Near convergence ($q \approx p$).** When generated and data samples are interleaved:
- Standard field: $w^+$ and $w^-$ are independent softmax distributions; $V_{\text{standard}}$ is the difference of two independent barycenters.
- Contrastive field: the joint softmax couples the weights. Increasing attraction to $y_j$ decreases repulsion from nearby $z_k$.

The coupling in the contrastive field is more conservative: it avoids the "double counting" that can occur when a nearby point is both the nearest data and nearest generated.

**Regime 3: Early training ($q$ far from $p$).** This is where the fields differ most. The contrastive field has an explicit $1/N$ uniform weighting of data directions, while the standard field uses softmax weighting. The contrastive field's attraction term averages over ALL data points equally, modulated by a correction from the joint softmax.

### 6.4 Key Structural Differences

| Property | Standard | Contrastive |
|----------|----------|-------------|
| Partition functions | 2 separate | 1 joint |
| Positive weights | $\operatorname{softmax}$ over $\{y_j\}$ | $1/N - p(y_j\|x)$ correction |
| Negative weights | $\operatorname{softmax}$ over $\{z_k\}$ | $p(z_k\|x)$ from joint softmax |
| Coupling | None (independent $w^+$, $w^-$) | Through shared partition $Z$ |
| Field at equilibrium | $V \approx 0$ when $q = p$ | $V \approx 0$ (up to $O(1/\tau)$ term) |
| Boundedness over $\phi$ | Unbounded (Prop 4) | Bounded at $-\log N$ |

---

## 7. Checking All Properties

### 7.1 Collapse Immunity

**Collapse**: $\phi = \text{const}$, so $\phi(x) = \phi(y_j) = \phi(z_k) = c$ for all inputs.

Then $s_\phi(x, c) = -\|c - c\| = 0$ for all candidates. Therefore:

$$p_\phi(c \mid x) = 1 / (N + M) \quad \text{for all } c$$

$$L_\phi(x) = \frac{1}{N} \sum_j \log(1/(N+M)) = -\log(N+M)$$

Is this the minimum? Not quite---the minimum of $L_\phi$ over all $\phi$ is:

$$\inf_\phi L_\phi(x) \to -\infty$$

achieved by making $p_\phi(y_j|x) \to 0$, i.e., $\phi$ separates $x$ from all data points and maps it close to generated points. However, this minimum is UNDESIRABLE and is not what the optimizer would target (we maximize $L_\phi$, not minimize).

Under maximization, collapse gives $L_\phi = -\log(N+M)$, which is strictly worse than the maximum of $-\log N$ (since $-\log(N+M) < -\log N$). So **collapse is a sub-optimal solution and would not be selected by the optimizer**. The contrastive loss is collapse-immune.

### 7.2 Scaling Behavior

Let $\phi_\alpha = \alpha \cdot \phi$ for scalar $\alpha > 0$. Then:

$$s_{\phi_\alpha}(x, c) = -\|\alpha \cdot \phi(x) - \alpha \cdot \phi(c)\| = -\alpha \cdot \|\phi(x) - \phi(c)\| = \alpha \cdot s_\phi(x, c)$$

Effective temperature: $\tau_{\text{eff}} = \tau / \alpha$. As $\alpha \to \infty$, $\tau_{\text{eff}} \to 0$, and the softmax approaches an argmax (nearest-neighbor). In this limit:

$$p_{\phi_\alpha}(c \mid x) \to \delta_{c = c^*} \quad \text{where } c^* = \operatorname{argmax}_c s_\phi(x, c) = \operatorname{argmin}_c \|\phi(x) - \phi(c)\|$$

If $c^* = y_j$ for some $j$ (nearest neighbor is a data point):

$$L_{\phi_\alpha}(x) \to \frac{1}{N} \cdot [\log 1 + (N-1) \cdot \log 0] = -\infty$$

Wait, this is problematic. In the argmax limit, only one candidate gets all the probability. If it's a data point $y_{j^*}$, then $p(y_{j^*}|x) \to 1$ and $p(y_j|x) \to 0$ for $j \ne j^*$, giving $L \to -\infty$.

Actually, we need to be more careful. With $\alpha \to \infty$, the softmax sharpens. If the nearest neighbor $c^*$ is unique and happens to be $y_{j^*}$:

$$\log p(y_{j^*} \mid x) \to 0$$

$$\log p(y_j \mid x) \to -\infty \quad \text{for } j \ne j^*$$

$$L_\phi(x) = \frac{1}{N} [0 + (N-1) \cdot (-\infty)] = -\infty$$

So **extreme scaling is NOT a useful exploit**. The optimizer would NOT choose $\alpha \to \infty$ because it gives $L \to -\infty$, which is the worst possible outcome.

**This is a self-regularizing property**: the contrastive loss naturally penalizes features that are too "sharp" (discriminative for individual points rather than groups). This is because the loss averages log-probabilities over ALL $N$ positives, not just the nearest one. Making any single positive dominate necessarily drives the others to zero.

This is fundamentally different from the standard $\Phi$, where scaling always helps (bigger features = bigger $\Phi$).

### 7.3 Equilibrium Analysis (the critical issue)

**Setup**: Suppose $q = p$ perfectly. Then $\{z_k\}$ and $\{y_j\}$ are i.i.d. samples from the same distribution.

For any feature map $\phi$, the similarities $s_\phi(x, y_j)$ and $s_\phi(x, z_k)$ have the same distribution (since $y$ and $z$ are drawn from the same distribution). In expectation, the data and generated candidates are indistinguishable.

At equilibrium, the optimal classifier cannot do better than chance:

$$p_\phi(y_j \mid x) \approx N / (N + M) \quad \text{for each } j \text{ (by symmetry)}$$

Therefore:

$$L_\phi^*(x) \approx \log(N / (N + M))$$

**When $N = M$**: $L_\phi^* \approx \log(1/2) = -\log 2 \approx -0.693$

**This is NOT zero!** The contrastive loss at equilibrium is a nonzero constant.

**Why this happens**: The contrastive classification task is inherently noisy at equilibrium because real and generated samples are identically distributed. No classifier can distinguish them, yet the loss for a random 50/50 classifier is $-\log 2$. This is the "Bayes error" of the classification problem.

### 7.4 Is the Equilibrium Issue Fatal?

**Arguments that it is NOT fatal:**

1. **The equilibrium value is a known constant.** When $N = M$, it is exactly $-\log 2$. This is predictable and can be subtracted.

2. **The gradient still vanishes at equilibrium.** If $q = p$ and the optimal $\phi$ gives $p(y_j|x) = N/(N+M)$ uniformly, then $\nabla_\phi L = 0$ (no direction improves the loss). Similarly, $\nabla_x L = 0$ because the field $V_{\text{contrastive}}(x) \approx 0$ by symmetry.

3. **What matters for training is the GRADIENT, not the value.** The generator is trained via $\nabla_x L_\phi(x)$, which provides the drifting field. As long as this gradient has the right direction (toward data when $q \ne p$, zero when $q = p$), the nonzero equilibrium value is irrelevant.

**Arguments that it IS a problem:**

1. **Monitoring**: The loss value $-\log 2$ at equilibrium is indistinguishable from "the loss at a point where $\phi$ has given up." Both give the same value.

2. **$\phi$ optimization**: When $q \approx p$, all $\phi$ are nearly equally good (or bad). The $\phi$ optimization landscape becomes flat, and $\phi$ updates may become noisy or unstable.

3. **Finite-sample effects**: Even when $q = p$, with finite $N$ and $M$, there will be statistical fluctuations. The optimal $\phi$ will exploit these fluctuations, potentially overfitting to the specific batch.

---

## 8. Connection to InfoNCE and Contrastive Learning

### 8.1 The InfoNCE Objective

The InfoNCE loss (Oord et al., 2018) is:

$$L_{\text{InfoNCE}} = \mathbb{E}\!\left[ \log\!\left( \frac{\exp(f(x,y^+))}{\exp(f(x,y^+)) + \sum_k \exp(f(x,y^-_k))} \right) \right]$$

where $y^+$ is a positive pair for $x$ and $y^-_k$ are negative samples. This is a lower bound on the mutual information $I(X; Y)$.

Our contrastive loss is a **multi-positive** generalization: instead of 1 positive, we have $N$ positives and average their log-probabilities.

### 8.2 Known Boundedness

The InfoNCE literature has established:
- $L_{\text{InfoNCE}} \in [-\log(1+M), 0]$
- This implies $I(X;Y) \ge -L_{\text{InfoNCE}}$ (mutual information lower bound)
- The bound is tight: no representation can achieve $L > 0$

Our result $L_\phi \in [-\infty, -\log N]$ is the multi-positive analog. The maximum $-\log N$ (rather than 0) reflects the fact that with $N$ positives sharing the denominator, even perfect classification gives each $p(y_j|x) = 1/N$.

### 8.3 Why Contrastive Learning Doesn't Have the Equilibrium Problem

In standard contrastive learning (SimCLR, CLIP):
- Positives are **structurally different** from negatives (e.g., augmented views of the same image vs. views of different images)
- At optimality, $\phi$ maps positive pairs close and negative pairs far
- There is always something to learn (the positive relationship is non-trivial)

In our generative setting:
- Positives (data) and negatives (generated) become **identically distributed** at equilibrium
- At optimality ($q = p$), the classification task is meaningless
- The loss saturates at $-\log 2$ regardless of $\phi$

This is a fundamental difference. The contrastive learning literature's guarantees about representation quality do NOT directly transfer to our equilibrium setting.

### 8.4 Analogy with GAN Discriminators

Our contrastive loss has a deep analogy with GAN discriminators:
- GAN discriminator: binary classification (real vs fake)
- Our $\phi$: multi-class classification (which real candidate matches query?)
- GAN equilibrium: discriminator outputs 0.5 for all inputs
- Our equilibrium: $p(y_j|x) = N/(N+M)$ for all candidates

In GANs, the equilibrium discriminator output of 0.5 gives a cross-entropy loss of $-\log 2$. The same constant appears here! This is not a coincidence: both frameworks reduce to optimal Bayesian classification at equilibrium.

---

## 9. Modifications to Address the Equilibrium Issue

### 9.1 Baseline Subtraction

Define the **shifted** contrastive loss:

$$L_\phi^{\text{shifted}}(x) = L_\phi(x) - L_{\text{baseline}}$$

where $L_{\text{baseline}} = \log(N/(N+M))$ is the equilibrium value.

**Properties:**
- At equilibrium ($q = p$): $L^{\text{shifted}} \approx 0$
- At maximum over $\phi$: $L^{\text{shifted}} = -\log N - \log(N/(N+M)) = -\log N + \log(N+M) - \log N = \log((N+M)/N^2)$
  Hmm, this doesn't simplify cleanly. For $N = M$: $L^{\text{shifted}}_{\max} = -\log N + \log 2 = \log(2/N)$

This shifts the range to $[L_{\min} + \log 2, \log(2/N)]$ when $N = M$.

**Issue**: This is a constant shift, so it doesn't change gradients. The gradient-based drifting field is **identical** whether we use $L$ or $L^{\text{shifted}}$. The subtraction only affects monitoring, not training.

### 9.2 Ratio-Based Objective

Define:

$$R_\phi(x) = L_\phi(x) / L_{\text{baseline}} = L_\phi(x) / \log(N/(N+M))$$

**Properties:**
- At equilibrium: $R \approx 1$
- At $\max_\phi$: $R = -\log N / \log(N/(N+M)) = \log N / \log((N+M)/N) > 1$

For $N = M$: $R_{\max} = \log N / \log 2$. So $R$ ranges from 1 (equilibrium) to $\log N / \log 2$ (max discrimination).

**Issue**: The division by a constant also doesn't change gradients (just rescales by $1/L_{\text{baseline}}$). Same drifting field.

### 9.3 Marginal Likelihood Correction

A more principled approach: define the **conditional contrastive loss** that accounts for the prior class ratio.

The prior probability that a random candidate is positive is $\pi_+ = N/(N+M)$. The **excess** discriminability is:

$$L_\phi^{\text{excess}}(x) = L_\phi(x) - \mathbb{E}_{\phi_0}[L_{\phi_0}(x)]$$

where $\phi_0$ is the "null" feature map (constant). This gives:

$$L_\phi^{\text{excess}}(x) = L_\phi(x) - \log(N/(N+M))$$

Again, a constant shift. **The gradient is unchanged.**

### 9.4 Asymmetric Weighting

Instead of $\frac{1}{N} \sum_j \log p(y_j|x)$, use a reweighted version:

$$L_\phi^{\text{reweighted}}(x) = \frac{1}{N} \sum_j \log p(y_j|x) - \frac{1}{M} \sum_k \log p(z_k|x)$$

This explicitly encourages data to have high probability AND generated to have low probability. At equilibrium ($p = q$):

$$L^{\text{reweighted}} = \log(N/(N+M)) - \log(M/(N+M)) = \log(N/M)$$

For $N = M$: $L^{\text{reweighted}} = 0$. **This achieves zero at equilibrium!**

The gradient of the additional term:

$$-\frac{1}{M} \sum_k \nabla_x \log p(z_k|x)$$

adds a term that pushes $x$ AWAY from locations where generated samples have high classification probability. This has a natural interpretation: not only should $x$ move toward data, but $x$ should move away from regions that "look generated."

**Issue**: This is essentially the log-ratio $\log(P_+/P_-) = \log(Z_+/Z_-) = \Phi(x)/\tau$, which brings us back to the original potential! The asymmetric weighting "undoes" the joint partition and reintroduces two separate terms. The boundedness may be lost.

Let me check: $L^{\text{reweighted}} = \frac{1}{N} \sum_j \log p_j - \frac{1}{M} \sum_k \log p_{N+k}$ where all $p_i$ use the joint softmax.

For the Prop 4 exploit: $p_j \to 1/N$, $p_k \to 0$ (for $k \ge 2$). Then:
    $\frac{1}{N} \cdot N \cdot \log(1/N) = -\log N$     (first term)
    $-\frac{1}{M} \cdot [\log(1/(N+1)) + (M-1) \cdot \log(0)] \to +\infty$  (second term)

So **$L^{\text{reweighted}}$ is UNBOUNDED**. This modification reintroduces the problem.

### 9.5 The Pragmatic Solution: Just Use $L_\phi$ as Is

After careful analysis, the simplest and most principled approach is:

**Use $L_\phi(x) = \frac{1}{N} \sum_j \log p_\phi(y_j \mid x)$ as the $\phi$-objective, without modification.**

Reasons:
1. The gradients are correct at all stages of training (not just equilibrium)
2. The equilibrium value of $-\log 2$ is harmless for training (gradients vanish anyway)
3. Boundedness is preserved
4. No additional hyperparameters

For monitoring, simply compare $L_\phi$ against the baseline $-\log(N/(N+M))$. If $L_\phi > \text{baseline}$, $\phi$ is successfully discriminating; if $L_\phi \approx \text{baseline}$, we are near equilibrium.

### 9.6 Alternative: $N/(N+M)$ Prior Correction (Label-Smoothed Contrastive)

A more subtle modification: change the target from "identify all positives" to "predict the correct posterior given the prior."

The Bayes-optimal posterior for candidate $c$ being positive is:

$$p^*(\text{positive} \mid c, x) = p(c \mid \text{positive}, x) \cdot \pi_+ / p(c \mid x)$$

Instead of maximizing $L_\phi(x)$, maximize the **calibrated** objective:

$$L_\phi^{\text{cal}}(x) = \frac{1}{N} \sum_j \log[ N \cdot p_\phi(y_j|x) ]$$

$$= \frac{1}{N} \sum_j [\log p_\phi(y_j|x) + \log N]$$

$$= L_\phi(x) + \log N$$

This shifts the equilibrium to $\log N + \log(N/(N+M)) = \log(N^2/(N+M))$.

For $N = M$: $\log(N/2)$, which goes to infinity with $N$. Not ideal.

### 9.7 Summary of Modifications

| Modification | Equilibrium value ($N=M$) | Bounded? | Changes gradients? |
|---|---|---|---|
| Original $L_\phi$ | $-\log 2$ | Yes | N/A |
| Baseline subtraction | $0$ | Yes | No |
| Ratio-based | $1$ | Yes | No (just rescale) |
| Asymmetric (+ neg term) | $0$ | **No!** | Yes |
| Use as-is + monitor | $-\log 2$ | Yes | N/A |

**Conclusion**: Modifications that achieve zero at equilibrium either don't change gradients (constant shifts) or reintroduce unboundedness (asymmetric weighting). The contrastive loss should be used as-is. The equilibrium value of $-\log 2$ is a feature, not a bug---it's the irreducible Bayes error of the classification task, analogous to the GAN discriminator saturating at $-\log 2$.

---

## 10. Practical Algorithm

### 10.1 Pseudocode

```
Algorithm: Contrastive Drifting with Joint Softmax

Input:
  - Generator f_theta (maps noise to samples)
  - Feature network phi (maps samples to feature space)
  - Data distribution p_data
  - Temperature tau > 0
  - Batch size B, number of data samples N, number of negative samples M
  - Learning rates lr_theta, lr_phi
  - Number of phi steps per generator step: K_phi

for step = 1, 2, ..., T do:

    # === Phase 1: Update phi (discriminator/critic) ===
    for k = 1, ..., K_phi do:
        Sample noise: epsilon ~ N(0, I), shape [B, noise_dim]
        Generate samples: x = f_theta(epsilon).detach()  # no grad to theta
        Sample data: {y_j}_{j=1}^N ~ p_data
        Sample negatives: {z_k}_{k=1}^M = x[random subset] or separate batch from q_theta

        # Compute features
        phi_x = phi(x)          # [B, phi_dim]
        phi_y = phi(y)          # [N, phi_dim]
        phi_z = phi(z)          # [M, phi_dim]

        # Pairwise similarities (for each query x_i)
        s_pos[i,j] = -||phi_x[i] - phi_y[j]||    # [B, N]
        s_neg[i,k] = -||phi_x[i] - phi_z[k]||    # [B, M]

        # Joint softmax (single partition per query)
        logits[i,:] = cat(s_pos[i,:], s_neg[i,:]) / tau    # [B, N+M]
        log_probs[i,:] = logits[i,:] - logsumexp(logits[i,:])   # [B, N+M]
        log_p_pos[i,j] = log_probs[i, j]    # first N columns

        # Contrastive loss (to maximize)
        L_phi = mean over i of [ (1/N) * sum_j log_p_pos[i,j] ]

        # Gradient ascent on phi
        phi.zero_grad()
        (-L_phi).backward()   # negate for gradient ascent
        clip_grad_norm(phi.parameters(), max_norm=1.0)
        phi_optimizer.step()
    end for

    # === Phase 2: Compute drifting field (no grad) ===
    with no_grad():
        Sample noise: epsilon ~ N(0, I)
        x = f_theta(epsilon)
        {y_j} ~ p_data
        {z_k} ~ q_theta  (or use x as negatives)

        phi_x = phi(x)
        phi_y = phi(y)
        phi_z = phi(z)

        # Joint softmax weights
        s_pos[i,j] = -||phi_x[i] - phi_y[j]||
        s_neg[i,k] = -||phi_x[i] - phi_z[k]||
        logits = cat(s_pos, s_neg) / tau
        p = softmax(logits, dim=-1)    # [B, N+M]
        p_pos = p[:, :N]               # [B, N]
        p_neg = p[:, N:]               # [B, M]

        # Drifting field (Eq. from Section 5)
        d_pos[i,j] = (y_j - x_i) / ||y_j - x_i||    # unit displacements
        d_neg[i,k] = (z_k - x_i) / ||z_k - x_i||

        V[i] = (1/tau) * [ (1/N) sum_j d_pos[i,j]
                          - sum_j p_pos[i,j] * d_pos[i,j]
                          - sum_k p_neg[i,k] * d_neg[i,k] ]

        target = phi_x + V    # target in phi-space

    # === Phase 3: Update generator ===
    x = f_theta(epsilon)   # recompute with grad
    loss = ||phi(x) - target||^2

    theta_optimizer.zero_grad()
    loss.backward()
    clip_grad_norm(f_theta.parameters(), max_norm=1.0)
    theta_optimizer.step()

end for
```

### 10.2 Implementation Notes

1. **Efficient computation**: The joint softmax over $N+M$ candidates can be computed efficiently using torch.logsumexp over concatenated logits. No need to separately compute positive and negative partition functions.

2. **Memory**: Pairwise distance computation requires $O(B \cdot (N+M))$ memory, same as the standard method.

3. **Numerical stability**: Use the log-sum-exp trick: subtract max logit before exponentiating.

4. **Negative sampling**: The negatives $\{z_k\}$ can be:
   - The same batch as $x$ (self-referential, with self-pair masking)
   - A separate batch from the generator (requires an extra forward pass)
   - Samples from an EMA generator (more stable)

5. **$\phi$ architecture**: Same as the current PhiNet---no need for L2 normalization of outputs! The contrastive loss is bounded regardless.

6. **$\tau$ selection**: The temperature $\tau$ plays the same role as in standard contrastive learning. Too small: hard nearest-neighbor matching, unstable gradients. Too large: uniform weights, no discrimination. Use $\tau = 0.1$-$0.5$ for 2D synthetic data, with possible annealing.

7. **Monitoring**: Track $L_\phi$ and compare to baseline $= \log(N/(N+M))$. The "discriminability gap" $L_\phi - \text{baseline}$ indicates how far $q$ is from $p$.

### 10.3 Practical Variant: Simplified Drifting Field

Instead of using the explicit gradient formula from Section 5, we can use a simpler approximation that is closer to the standard drifting field:

$$V_{\text{simple}}(x) = \sum_j w^+_j \frac{y_j - x}{\|y_j - x\|} - \sum_k w^-_k \frac{z_k - x}{\|z_k - x\|}$$

where the weights are extracted from the JOINT softmax:

$$w^+_j = p_\phi(y_j \mid x) \;/\; \sum_{j'} p_\phi(y_{j'} \mid x) \quad \text{(renormalized positive weights)}$$

$$w^-_k = p_\phi(z_k \mid x) \;/\; \sum_{k'} p_\phi(z_{k'} \mid x) \quad \text{(renormalized negative weights)}$$

This preserves the joint softmax structure (and hence the coupling between positives and negatives via the shared partition function) while maintaining the familiar attraction-minus-repulsion form of the standard drifting field. The key difference from the standard method is that $w^+_j$ and $w^-_k$ are extracted from a single softmax, not two independent ones.

---

## 11. Honest Assessment: Strengths and Weaknesses

### Strengths

1. **Boundedness**: The $\max_\phi L_\phi = -\log N$ result completely resolves the unboundedness problem of Prop 4. No normalization of $\phi$ is needed.

2. **Self-regularization**: Extreme scaling of $\phi$ ($\alpha \to \infty$) gives $L \to -\infty$, so the optimizer naturally avoids degenerate features.

3. **Principled**: The loss has a clear information-theoretic interpretation (multi-positive InfoNCE, lower bound on mutual information).

4. **Simple**: One partition function instead of two. The implementation is straightforward.

5. **Collapse-immune**: Constant $\phi$ gives $L = -\log(N+M)$, which is suboptimal under maximization.

### Weaknesses

1. **Equilibrium value is $-\log 2$ (for $N=M$), not 0.** This is cosmetic (doesn't affect gradients) but complicates monitoring. The loss never reaches 0 even when $q = p$ perfectly.

2. **$\phi$ instability near equilibrium.** When $q \approx p$, all $\phi$ are nearly equally good (or bad). The $\phi$ optimization landscape becomes flat, and $\phi$ updates may become noisy or unstable. This is the contrastive learning analog of GAN discriminator instability.

3. **The "right" drifting field is different.** The contrastive gradient (Section 5) gives a field of the form $(1/N) \sum d_j - \sum p_c d_c$, which differs from the standard $W^+ d^+ - W^- d^-$ form. It is unclear which field has better empirical properties.

4. **The $\max_\phi$ value $-\log N$ decreases with $N$.** Larger batches make the maximum more negative, potentially making the loss harder to optimize. In contrast, the standard $\Phi$ increases with $N$ (logarithmically).

5. **Possible conflict between $\phi$ and $\theta$ objectives.** $\phi$ tries to discriminate real from generated (adversarial); $\theta$ tries to make them indistinguishable (generative). This is the GAN training dynamic, with all its well-known instabilities. The standard drifting formulation avoids this by using $\phi$ to maximize $\|V\|^2$, which is cooperative rather than adversarial.

### Key Open Questions

1. **Does the bounded contrastive loss actually improve training stability in practice?** The theoretical boundedness is nice, but does it translate to better empirical convergence?

2. **Is the adversarial $\phi$-$\theta$ dynamic stable?** The standard drifting model avoids this by having $\phi$ maximize $\|V\|^2$ (cooperative). The contrastive formulation introduces a GAN-like adversarial game.

3. **How does the drifting field compare empirically?** The contrastive field and the standard field have different weighting schemes. Which one gives better sample quality?

4. **Can we get the best of both worlds?** Use the contrastive loss for $\phi$ (bounded), but the standard drifting field for the generator (well-tested)?

---

## 12. Appendix: Detailed Calculation of Equilibrium Behavior

### Setup

Assume $q = p$ (the generator has perfectly learned the data distribution). Let $\{y_j\}$ and $\{z_k\}$ be i.i.d. from $p$, and let $x \sim p$.

### Optimal $\phi$ at Equilibrium

For any $\phi$, the expected contrastive loss is:

$$\mathbb{E}[L_\phi] = \mathbb{E}_{x,y,z}\!\left[ \frac{1}{N} \sum_j \log p_\phi(y_j \mid x) \right]$$

Since $y_j$ and $z_k$ are i.i.d. from $p$, by symmetry:

$$\mathbb{E}[p_\phi(y_j \mid x)] = N / (N + M) \quad \text{for each } j$$

By Jensen's inequality ($\log$ is concave):

$$\mathbb{E}[\log p_\phi(y_j \mid x)] \le \log \mathbb{E}[p_\phi(y_j \mid x)] = \log(N/(N+M))$$

Therefore:

$$\mathbb{E}[L_\phi] \le \log(N/(N+M))$$

For $N = M$: $\mathbb{E}[L_\phi] \le -\log 2$.

Is this tight? When $\phi = \text{const}$, $p(c|x) = 1/(N+M)$ deterministically, so $\log p(y_j|x) = -\log(N+M)$ and $\mathbb{E}[L] = -\log(N+M) < -\log 2$. So the constant $\phi$ does NOT achieve the bound.

The bound $\log(N/(N+M))$ is achieved in the limit of "any $\phi$" when the fluctuations in $p(y_j|x)$ are small (i.e., $p(y_j|x) \approx N/(N+M)$ with high probability). This occurs when $\phi$ produces features that are "smooth" enough that individual candidate similarities don't vary much.

Actually, any $\phi$ achieves $\mathbb{E}[p_\phi(y_j|x)] = N/(N+M)$ exactly by symmetry (since $y$ and $z$ are exchangeable under $q = p$). But $\mathbb{E}[\log p] < \log \mathbb{E}[p]$ unless $p$ is constant. The gap is the variance:

$$\mathbb{E}[\log p] \approx \log(\mathbb{E}[p]) - \operatorname{Var}(p) / (2(\mathbb{E}[p])^2) + \cdots$$

So $\mathbb{E}[L_\phi] \approx -\log 2 - \operatorname{Var}(p_\phi(y_j|x)) / (2(N/(N+M))^2)$

The supremum over $\phi$ of $\mathbb{E}[L_\phi]$ at equilibrium is **strictly less than** $-\log 2$, approaching $-\log 2$ only as the variance $\to 0$ (which happens for smooth or constant $\phi$).

This means: at equilibrium, the optimal $\phi$ is one that makes $p(y_j|x)$ as constant as possible. This is the "most confused" classifier, consistent with the interpretation that no features help at equilibrium.

### Gradient at Equilibrium

When $p(y_j|x) = N/(N+M)$ and $p(z_k|x) = M/((N+M)M) = 1/(N+M)$:

$$V_{\text{contrastive}}(x) = \frac{1}{\tau} \left[ \frac{1}{N} \sum_j d_j \;-\; \sum_c \frac{1}{N+M}\, d_c \right]$$

$$= \frac{1}{\tau} \left[ \frac{1}{N} \sum_j d_j \;-\; \frac{1}{N+M} \left(\sum_j d_j + \sum_k d_k\right) \right]$$

$$= \frac{1}{\tau} \left[ \left(\frac{1}{N} - \frac{1}{N+M}\right) \sum_j d_j \;-\; \frac{1}{N+M} \sum_k d_k \right]$$

$$= \frac{1}{\tau} \left[ \frac{M}{N(N+M)} \sum_j d_j \;-\; \frac{1}{N+M} \sum_k d_k \right]$$

For $N = M$:

$$= \frac{1}{\tau} \cdot \frac{1}{2N} \left[ \frac{1}{N} \sum_j d_j \;-\; \frac{1}{N} \sum_k d_k \right]$$

As $N \to \infty$, $\frac{1}{N} \sum_j d_j \to \mathbb{E}_{y \sim p}[(y-x)/\|y-x\|]$ and similarly for $z$. Since $y$ and $z$ have the same distribution: the two expectations are equal, and $V \to 0$.

**The gradient vanishes at equilibrium, as desired.**

---

## 13. Summary

### The Direction 5 Proposal

Replace the two-partition selection potential $\Phi(x) = \operatorname{LSE}(\{s(x,y)\}) - \operatorname{LSE}(\{s(x,z)\})$ with the single-partition contrastive loss $L_\phi(x) = \frac{1}{N} \sum_j \log p_\phi(y_j \mid x)$, where $p$ uses a joint softmax over all candidates.

### Key Results

1. **Boundedness**: $\sup_\phi L_\phi = -\log N$ (vs. $+\infty$ for standard $\Phi$). No $\phi$ normalization needed.

2. **Self-regularization**: Extreme $\phi$ (collapse, infinite scaling) are naturally penalized.

3. **Correct gradients**: The drifting field derived from $\nabla_x L$ has the right attraction-repulsion structure.

4. **Equilibrium**: $L_\phi \to \log(N/(N+M)) \approx -\log 2$ (for $N=M$). Nonzero but harmless (gradients vanish).

5. **Connection**: $L_\phi = \frac{1}{N} \sum_j \log w^+_j + \log \sigma(\Phi/\tau)$. The contrastive loss is a sigmoid-compressed version of the standard potential, with an entropy correction.

### Recommendation

Direction 5 is theoretically clean and resolves the boundedness problem. The main risk is that the adversarial $\phi$-$\theta$ dynamic may be less stable than the cooperative $\max$-$\|V\|^2$ approach. An empirical comparison on the 2D synthetic benchmarks (gaussian_mixture, checkerboard, swiss_roll, etc.) would determine whether the theoretical advantages translate to practice.

A hybrid approach may be optimal: use the contrastive loss for the $\phi$ objective (bounded, principled) but the standard or simplified drifting field formula for the generator update (well-tested, stable).
