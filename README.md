# Learning Elliptic Curve Arithmetic with Deep Neural Networks

*An Investigation of Grokking, Algorithmic Generalization, and Neural Cryptographic Computation*

**Isaac Irwin**

**Brigham Young University — CS 474 Deep Learning, Fall 2026**

Can a neural network learn the group operation of an elliptic curve over a finite field, rather than only memorize its addition table? This project compares multilayer perceptrons (MLPs) and Transformer encoders on exact, programmatically generated arithmetic datasets. It investigates delayed generalization (**grokking**), weight decay, commutativity-related data leakage, post-generalization instability, the composition of learned addition into elliptic curve ElGamal decryption, and Fourier/SVD analysis of learned point embeddings.

The saved experiments show that MLPs memorized their training sets without useful held-out addition accuracy, while suitable Transformers generalized after long periods of memorization. Generalization also occurred when reversed pairs were kept in the same split. A simple learning-rate reduction stabilized the successful p=17 experiment, although larger-curve runs still showed imperfections. One Transformer recovered an entire chapter of *Pride and Prejudice* exactly. In the error-propagation experiment, **99.45% overall addition accuracy produced only 73% decryption accuracy** for one checkpoint.

Embedding analysis also found 86.92% of the successful adaptive model’s centered energy in three Fourier frequency pairs, although its original 2D SVD projection did not form a simple circle. A second generalized Transformer concentrated 98.51% in two pairs. Read the [final project report](REPORT.md) for the experimental story.

These are observations on small, fixed curves and mostly one seed, not evidence that the models discovered a general elliptic curve algorithm. **This is an educational research project, not an attack against modern elliptic curve cryptography.** Decryption uses the known private key.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/transformer_grokking.png" alt="Training and validation curves showing delayed generalization" width="100%">
      <p><em>Delayed generalization (grokking) of elliptic curve addition on E(F_17) with weight decay 1.0.</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/error_propagation.png" alt="Neural addition accuracy compared with ElGamal decryption accuracy" width="100%">
      <p><em>Error propagation from single-step neural addition to composite ElGamal decryption.</em></p>
    </td>
  </tr>
</table>

**Keywords:** Elliptic Curve Cryptography, Deep Learning, Grokking, Transformers, Multilayer Perceptrons, Algorithmic Generalization, Finite Fields, Group Theory, ElGamal Encryption, Discrete Logarithm Problem, AdamW, Weight Decay, Adaptive Learning Rates, Error Propagation, Commutativity, Neural Arithmetic, Fourier Analysis, SVD, Learned Embeddings, PyTorch, SageMath.

## Contents

- [Research questions](#research-questions)
- [Mathematical background](#mathematical-background)
- [Datasets and splitting](#datasets-and-splitting)
- [Models and training](#models-and-training)
- [Experiments and results](#experiments-and-results)
- [Fourier and SVD embedding analysis](#experiment-10-fourier-and-svd-embedding-analysis)
- [Running embedding analysis](#running-embedding-analysis)
- [Final project report](REPORT.md)
- [Key findings](#key-findings)
- [Installation and environment](#installation-and-environment)
- [Running the experiments](#running-the-experiments)
- [Command-line reference](#command-line-reference)
- [Programmatic usage](#programmatic-usage)
- [Outputs and checkpoints](#outputs-and-checkpoints)
- [Repository structure](#repository-structure)
- [Limitations and future work](#limitations-and-future-work)
- [References](#references)
- [Sources for results and figures](#sources-for-results-and-figures)

## Research questions

1. Can MLPs generalize to unseen elliptic curve additions, and do Transformers perform better?
2. Does learning exhibit grokking, and how does weight decay affect memorization and generalization?
3. Does generalization persist after eliminating reversed-pair leakage? How much training coverage is needed in the tested settings?
4. Why can accuracy collapse after successful generalization? Can learning-rate reductions improve stability?
5. How does behavior change with curve size and the number of optimizer updates?
6. Can a model predict the private scalar from a point in a small subgroup?
7. Can learned addition be composed into scalar multiplication and ElGamal decryption? How do elementary errors affect the composite computation?

## Mathematical background

### Finite fields and elliptic curves

For a prime p, the finite field $\mathbb F_p$ consists of residues modulo p. Addition and multiplication are reduced modulo p. Division by a nonzero b means multiplication by its modular inverse: $b^{-1}b\equiv1\pmod p$. Fermat's theorem gives $b^{-1}\equiv b^{p-2}\pmod p$. Zero has no inverse; `mod_inverse()` raises `ZeroDivisionError` for zero modulo p. The helper is named `mod_divsion()` in this implementation.

The project uses short Weierstrass curves with prime p greater than 3:

$$
E: y^2=x^3+Ax+B\pmod p,
\qquad 4A^3+27B^2\not\equiv0\pmod p.
$$

The second condition excludes singular curves. The curve consists of the coordinate pairs satisfying the equation, together with a special **point at infinity**, $\mathcal O$, represented by Python `None`. Elliptic curve addition is a closed, associative, commutative group operation. The identity is $P+\mathcal O=P$, and the inverse of $P=(x,y)$ is $-P=(x,-y\bmod p)$.

For finite points $P=(x_1,y_1)$ and $Q=(x_2,y_2)$ that are not inverses, the slope is

$$
\lambda=
\begin{cases}
(y_2-y_1)(x_2-x_1)^{-1} & P\ne Q,\\
(3x_1^2+A)(2y_1)^{-1} & P=Q.
\end{cases}
$$

Then, with all arithmetic modulo p,

$$
x_3=\lambda^2-x_1-x_2,\qquad
 y_3=\lambda(x_1-x_3)-y_1,\qquad P+Q=(x_3,y_3).
$$

`addition()` handles infinity before applying these formulas and returns infinity for inverse points. In particular, doubling a point with y=0 returns infinity rather than attempting to invert zero. Finite coordinates are reduced modulo p. The arithmetic functions generally assume valid curve points; use `is_point_on_curve()` when accepting external points. Identity addition returns its other input unchanged, so canonical coordinates should be used with point-ID dictionaries.

The terminology matters:

| Quantity | Meaning |
|---|---|
| Field size p | Number of residues available for each coordinate |
| Curve order $N=\lvert E(\mathbb F_p)\rvert$ | Number of curve points, including infinity |
| Point order $\mathrm{ord}(G)$ | Smallest positive n for which $nG=\mathcal O$ |
| Subgroup order n | Number of elements in the cyclic subgroup generated by G; equal to its point order |

The curve order is not generally p. SageMath computes curve and finite-point orders in a separate process; point membership and group arithmetic are implemented in [ecc.py](ecc.py).

### Scalar multiplication and discrete logarithms

Scalar multiplication is repeated addition:

$$
kP=\underbrace{P+\cdots+P}_{k\text{ times}},\qquad 0P=\mathcal O.
$$

Double-and-add processes the binary digits of k, accumulating a point when a bit is set and doubling the working point each iteration. This takes $O(\log k)$ group operations for positive k, not k additions. The implementation rejects negative scalars and supports infinity.

Given $Q=kG$, computing Q from k and G is scalar multiplication. Recovering k from Q and G is the **elliptic curve discrete logarithm problem**. The experiments use subgroups small enough to enumerate completely. They do not represent the difficulty of discrete logarithms in practical cryptographic groups.

### Elliptic curve ElGamal

For a generator G of prime order n, choose a private key $k\in\lbrace 1,\ldots,n-1\rbrace$ and publish $Q=kG$. A plaintext is a subgroup point M. Encryption chooses a fresh nonzero scalar r:

$$
C_1=rG,\qquad C_2=M+rQ.
$$

Decryption with the known private key computes

$$
C_2-kC_1=M+r(kG)-k(rG)=M.
$$

[crypto.py](crypto.py) rejects infinity or off-curve generators, requires prime n, and requires $n^2\nmid N$. The latter restriction makes the n-torsion subgroup test unambiguous here: `is_in_subgroup(M)` checks curve membership and $nM=\mathcal O$. Infinity is allowed as a plaintext; it is not a valid public key. Private keys and encryption nonces use `secrets`, while the experimental dataset generator uses a seeded NumPy generator.

Text encoding is deliberately simple. UTF-8 converts text to bytes; each byte becomes two nibbles between 0 and 15. Nibble i is represented by iG, including infinity for zero. Decoding uses a lookup table of 0G through 15G, rebuilds the bytes, and decodes UTF-8. This requires at least 16 distinct subgroup points. Invalid point codes or invalid UTF-8 can make recovery fail. This is an educational point encoding, not a production cryptographic message format.

## Datasets and splitting

All arithmetic datasets are generated locally by [data.py](data.py); nothing is downloaded. `enumerate_points()` lists infinity first, then scans x and y in increasing order for solutions to the curve equation. `create_point_mapping()` constructs mutually inverse dictionaries, with infinity assigned ID 0.

Models see **integer labels for points**, not their x/y coordinates. For example, ID 5 simply names one point. The label does not tell the model how that point participates in addition.

### Addition

$$
\mathcal D_{\mathrm{add}}=\lbrace ((P,Q),P+Q):P,Q\in E(\mathbb F_p)\rbrace.
$$

A curve with N points gives $N^2$ ordered samples. `generate_addition_data_set()` returns a `TensorDataset` and both mappings. Inputs have shape `(N*N, 2)`, targets have shape `(N*N,)`, both use `torch.long`, and the classifier has N output classes.

For p=17, A=B=2, `(5,1)` has ID 5 and `(6,3)` has ID 7. Their sum `(10,6)` has ID 13, so one sample is input `[5, 7]`, target `13`.

The following counts were verified by directly enumerating solutions of the defining equation, including infinity:

| p | A | B | Curve order N | Ordered examples $N^2$ | Unordered groups $N(N+1)/2$ |
|---:|---:|---:|---:|---:|---:|
| 17 | 2 | 2 | 19 | 361 | 190 |
| 31 | 2 | 2 | 26 | 676 | 351 |
| 97 | 2 | 2 | 115 | 13,225 | 6,670 |

### Discrete logarithms

$$
\mathcal D_{\mathrm{log}}=\lbrace (kG,k):0\leq k<n\rbrace.
$$

`select_generator()` examines finite curve points and chooses the first point attaining the largest eligible prime order, subject to $n^2\nmid N$. It uses repeated Sage calls, which can be slow. Saved runs selected G=(0,6), n=19 for p=17, and G=(9,19), n=23 for p=97.

Inputs have shape `(n, 1)` and contain the point ID of kG in the **list of all curve points**. Targets have shape `(n,)` and are scalar classes 0 through n−1. Both are `torch.long`. The model chooses one scalar from a list of possible answers; it does not predict a number on a continuous scale.

### Decryption

`generate_decryption_dataset()` draws k and r uniformly from 1 through n−1 and a message scalar m from 0 through n−1. Exact arithmetic constructs $Q=kG$, $M=mG$, and the ciphertext. Inputs have shape `(num_samples, 3)` and contain `[C1_id, C2_id, k]`; targets are plaintext point IDs of shape `(num_samples,)`, all `torch.long`.

The dataset is used to **evaluate a model trained on addition**. The `decryption` CLI experiment trains an addition model when no checkpoint is supplied; it does not train directly on ciphertext triples. The evaluation loop reads the private key and composes neural additions through the decryption algorithm.

The same seed and cryptographic setup produce the same randomized samples. The error-propagation script generates one dataset and reuses it across all checkpoints. Text encryption uses `secrets`, so `--seed` does not reproduce the same text ciphertexts or private key.

### Training, validation, and testing

- **Random** (`--split_mode random`, default): shuffles individual samples with a local seeded PyTorch generator. Training receives `int(N_samples * train_fraction)` samples; the remainder is divided equally, with an odd extra sample going to testing.
- **Commutative** (`--split_mode commutative`): groups indices by `(min(p_id, q_id), max(p_id, q_id))`, shuffles groups with the seed, splits the groups, and flattens their indices into three `Subset` objects. Off-diagonal groups contain both orders; diagonal groups contain one sample. Training fractions apply to groups, so sample fractions are approximate.

An unordered addition problem can leak across a random split: observing (P,Q) provides the answer to (Q,P). This is especially important for the Transformer, which gives the same prediction when the two inputs are swapped. The commutative split keeps both orders together, including in the addition model used for decryption. It is rejected for discrete logarithms.

**Held-out test accuracy** measures only the test subset. **Overall addition-table accuracy** measures all ordered pairs, including training examples. They answer different questions and must not be substituted for each other.

## Models and training

### Architectures

The MLP learns a vector of numbers for each point ID, called an **embedding**. It joins the two vectors into one longer vector, passes it through fully connected layers with ReLU activations, and produces a score for each possible answer. Swapping the two inputs can change its prediction.

```text
Point IDs → shared embedding lookup → flatten → [Linear → ReLU] × L → Linear → answer scores
```

The Transformer also learns one vector per point ID. Its attention layers let each input use information from the other input. It averages the resulting vectors (**mean pooling**) and scores each possible answer. The PyTorch encoder layers include attention, fully connected layers, shortcut connections that add a layer’s input back into its output, and normalization to control the scale of internal values.

```text
Point IDs → shared embedding lookup → Transformer encoder × L → mean pooling → Linear → answer scores
```

The model does not attach a position label to either input. Swapping the points swaps their internal representations, but averaging those representations gives the same result, apart from small numerical rounding differences. This matches the fact that P+Q=Q+P. The model uses the encoder part of the [Transformer architecture](https://arxiv.org/abs/1706.03762) to choose an answer; it is not the full translation system described in that paper.

| Default setting | MLP | Transformer |
|---|---|---|
| Point embedding dimension | 32 | 32 |
| Layers (`--num_layers`) | 2 hidden linear/ReLU layers | 2 encoder layers |
| Hidden dimension | 128 | Feedforward width 128 |
| Attention heads | Not used | 4 |
| Dropout | Not used | 0.0 |
| Aggregation | Flatten | Mean pooling |
| Outputs | N addition classes, or n log classes | Same |
| Parameters for p=17 addition | 27,891 | 26,643 |

The Transformer embedding dimension must be divisible by its number of heads. The output scores are often called **logits**. Neither model converts these scores to probabilities in `forward()` because the training loss handles that calculation.

### Objective and optimization

Training uses **cross-entropy loss**, which penalizes assigning a low probability to the correct answer. For m labeled samples, it is

$$
\mathcal L(\theta)=-\frac1m\sum_{i=1}^{m}\log p_\theta(y_i\mid x_i).
$$

Training uses AdamW, with default learning rate 0.001, weight decay 0.01, batch size 64, and 10,000 epochs. An epoch traverses the training subset; each minibatch produces one optimizer update. AdamW decouples weight decay from the gradient update; it is not interchangeable with adding an L2 penalty to Adam's objective. See [Loshchilov and Hutter](https://arxiv.org/abs/1711.05101).

Validation runs after each epoch. The best checkpoint maximizes validation accuracy, breaking ties with lower validation loss. Test results never select checkpoints. Recorded training accuracy aggregates predictions made during minibatch updates; validation accuracy is measured afterward with fixed weights, so their first perfect epochs are not directly identical measurements.

With `--adaptive_lr`, the optimizer rate is multiplied by 0.1 **after** the first epoch whose validation accuracy equals exactly 1.0. A second reduction occurs after another 1,000 epochs, irrespective of intervening accuracy. The resulting rate stays fixed. The delay and factor are fixed in code, not CLI parameters. The history records the rate used during each epoch; optimizer state contains the rate for the next epoch. Validation history restores the trigger epoch on resume. The flag is disabled by default.

## Experiments and results

Results below were checked against the saved local artifacts on **2026-12-09**. All listed runs use A=B=2 and seed 42. Unless stated otherwise, embeddings are 32-dimensional, hidden/feedforward width is 128, there are two layers, and Transformer heads/dropout are 4/0.0. Percentages are rounded to two decimals. “Best test” always means the test accuracy of the **validation-selected** checkpoint. A dash means the metric was not saved, not zero.

Run IDs R0–R18 refer to the [list of saved runs](#sources-for-results-and-figures). The source `runs/` directories are gitignored; the selected figures are copied unchanged into `docs/figures/` for GitHub. Tables summarize existing experiments, not newly executed training runs.

### Experiment 1: MLP baseline

**Question:** Does a conventional embedding-based MLP learn unseen additions? R0 and R1 used p=17, random 40% training coverage, learning rate 0.001, batch size 64, and 10,000 epochs.

| Run | Weight decay | First perfect training epoch | Final train | Final validation | Final test |
|---|---:|---:|---:|---:|---:|
| R0 | 0.01 | 47 | 100% | 0% | 0% |
| R1 | 1.0 | 57 | 100% | 0% | 0% |

Both memorized training data, but neither generalized in these configurations. Increasing weight decay alone was insufficient. This does not rule out other MLP architectures or representations.

![MLP training accuracy saturates while validation remains near zero](docs/figures/mlp_memorization.png)

*Figure 1. R0: memorization without held-out generalization. Source: `training_history.png`.*

### Experiment 2: Transformer and grokking

**Question:** Does self-attention improve generalization, and does it occur only after memorization? These p=17 runs used random 40% splits. The table also supplies a numerical comparison with the MLP baseline above; no combined architecture-comparison figure was saved.

| Run | Weight decay | LR | Batch | Epochs | First perfect train | Final validation | Best test | Final test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R3 | 0.01 | 0.001 | 64 | 10,000 | 75 | 38.89% | — | 42.20% |
| R4 | 0.5 | 0.001 | 64 | 10,000 | 81 | 48.15% | 81.65% | 48.62% |
| R5 | 1.0 | 0.001 | 64 | 10,000 | 98 | 99.07% | 99.08% | 94.50% |
| R2 | 1.0 | 0.0003 | 64 | 20,000 | 299 | 76.85% | 75.23% | 75.23% |

R5's training accuracy became perfect early, while validation improved much later. Grokking describes this delayed generalization, not simply high final accuracy. Stronger weight decay helped in these runs, but comparisons mix training duration and optimization trajectories; they do not establish a universal best setting. The random split also overstates generalization to entirely unseen unordered pairs.

![Transformer learns training data early and generalizes much later](docs/figures/transformer_grokking.png)

*Figure 2. R5: delayed improvement under weight decay 1.0. Source: `training_history.png`.*

The longer batch-512 random-split run R6 first reached perfect training accuracy at epoch 94 and perfect validation accuracy at epoch 19,758. Its checkpoint history extends to epoch 30,000, ending at 89.81% validation accuracy. **Important note about the saved files:** its directory's `results.json`, `history.json`, and some figures were overwritten by an older decryption evaluation at the best checkpoint, epoch 25,857. Those JSON test results describe that loaded model, not the final training checkpoint. The final checkpoint itself remains present; the separate error-propagation CSV reports its overall addition accuracy as 92.24% and decryption accuracy as 41.3%.

### Experiment 3: Commutativity leakage and training coverage

**Question:** Does generalization survive removing reversed-pair leakage? R7, R9, R10, and R11 used commutative splits, weight decay 1.0, LR 0.001, batch size 512, and 30,000 epochs.

| Run | Requested training fraction | Actual train/val/test samples | First perfect validation | Best test | Final test |
|---|---:|---|---:|---:|---:|
| R7 | 40% | 146 / 109 / 106 | Never | 3.77% | 4.72% |
| R9 | 65% | 236 / 63 / 62 | 6,171 | 100% | 27.42% |
| R10 | 75% | 272 / 45 / 44 | 6,013 | 100% | 100% |
| R11 | 85% | 307 / 26 / 28 | 4,101 | 100% | 0% |

At 40%, training still reached 100%, but validation ended at 7.34%; the model did not generalize well. Higher coverage produced perfect validation-selected test checkpoints, demonstrating generalization beyond reversed training pairs. This is an observed coverage effect in these configurations, not a theoretical threshold. Higher coverage also reduces the held-out set and does not guarantee a stable final model.

### Experiment 4: Post-grokking instability

**Question:** Why does performance deteriorate after successful generalization? R9 and R11 ended far below their best checkpoints. In R9, validation accuracy after its first perfect epoch ranged from 0% to 100%, with a mean of 71.21% through epoch 30,000. R11 likewise reached perfect validation and later ended at 0% test accuracy.

![Commutativity-aware training shows repeated late accuracy collapses](docs/figures/commutative_instability.png)

*Figure 3. R9: delayed generalization followed by repeated instability. Source: `training_history.png`.*

Batch size and LR changes did not uniformly remove the problem: R6 used batch 512 but still collapsed; the lower constant LR in R2 never reached perfect validation within 20,000 epochs. R4's lower weight decay had a large best-to-final gap. These are exploratory comparisons, not enough to isolate which setting caused each change.

The recurring spikes are qualitatively related to the adaptive-optimizer behavior studied in the [Slingshot Mechanism](https://arxiv.org/abs/2206.04817) and [Slingshot Effect](https://machinelearning.apple.com/research/slingshot-effect) papers. This project did not trace weight norms or establish that the same mechanism caused its failures.

### Experiment 5: Adaptive learning-rate stabilization

**Question:** Can smaller steps preserve a discovered solution? R8 used the same p=17 commutative 65% coverage, weight decay 1.0, batch size 512, and initial LR 0.001, but enabled the two reductions and ran for 15,000 epochs.

Its first perfect validation epoch was 7,308. LR history contains 0.001 through that epoch, 0.0001 from epoch 7,309, and 0.00001 from epoch 8,309. Validation stayed perfect for every subsequent recorded epoch, and final test accuracy was 100%.

| Schedule | Observation window after first perfect validation | Minimum validation | Mean validation | Perfect epochs in window |
|---|---|---:|---:|---:|
| Constant LR, R9 | 6,172–15,000 | 0% | 82.04% | 5,790 / 8,829 |
| Adaptive LR, R8 | 7,309–15,000 | 100% | 100% | 7,692 / 7,692 |

The windows end at the same epoch but start at each run's first perfect validation epoch. These runs were separate executions, not continuations from exactly the same saved model; even their first perfect epochs differ. The comparison supports improved stability in this experiment, not universal convergence guarantees.

![Adaptive learning rate preserves perfect validation after generalization](docs/figures/adaptive_stability.png)

*Figure 4. R8: instability before generalization, followed by stable perfect validation after the trigger. Compare with Figure 3. Source: `training_history.png`.*

A useful geometric motivation is that larger steps can explore the loss landscape, whereas smaller steps can refine a discovered solution. This is intuition, not a demonstrated explanation of these trajectories or proof of convergence to a local minimum.

### Experiment 6: Larger elliptic curves

**Question:** Does successful learning extend to larger fixed tables? R8, R12, and R13 used commutative 65% splits, adaptive LR, weight decay 1.0, and batch size 512. Each curve had its own point labels and separately trained model.

| Run / p | Curve order | Addition samples | Train samples | Parameters | First perfect train | First perfect val | Best test | Final test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R8 / 17 | 19 | 361 | 236 | 26,643 | 89 | 7,308 | 100% | 100% |
| R12 / 31 | 26 | 676 | 435 | 27,098 | 122 | 7,154 | 98.35% | 100% |
| R13 / 97 | 115 | 13,225 | 8,603 | 32,883 | 508 | 506 | 100% | 100% |

R8 ran 15,000 epochs; R12 and R13 ran 20,000. There were 1, 1, and 17 optimizer updates per epoch, respectively. Thus first perfect validation occurred after approximately **7,308**, **7,154**, and **8,602** updates. The p=97 result is rapid generalization in epoch terms, with training and validation becoming perfect together, rather than the same long memorization/generalization gap seen at p=17. Validation can become perfect first because training accuracy is accumulated during updates.

![Larger p97 curve has rapid initial generalization but occasional later spikes](docs/figures/larger_curve_p97.png)

*Figure 5. R13: rapid generalization and occasional later disturbances. Source: `training_history.png`.*

The scheduler did not make every later epoch perfect: R12 ended at 98.33% validation despite 100% final test, and R13's minimum validation accuracy after its first perfect epoch was 2.17%, although 19,385 of 19,494 later epochs were perfect. Validation selection also need not maximize test accuracy: R12's best checkpoint scored below its final checkpoint. These results establish learning on several small fixed curves, not evidence that the method keeps working as curves grow arbitrarily large or that it works on a new curve without retraining.

### Experiment 7: Discrete logarithm learning

**Question:** Can the model recover scalars for points it did not see during training? R15–R18 used a random 70% split, LR 0.001, weight decay 1.0, batch 512, and 5,000 epochs, without adaptive LR. Subgroup sizes were 19 and 23, giving train/validation/test counts of 13/3/3 and 16/3/4.

| Run | Architecture | p | Final train | Final validation | Best-checkpoint test | Final test |
|---|---|---:|---:|---:|---:|---:|
| R15 | MLP | 17 | 100% | 0% | 0% | 0% |
| R16 | MLP | 97 | 100% | 0% | 25% | 0% |
| R17 | Transformer | 17 | 100% | 0% | 0% | 0% |
| R18 | Transformer | 97 | 100% | 0% | 0% | 0% |

All best checkpoints were selected at epoch 1. R16's 25% is one correct prediction out of four, not evidence of learned generalization. R17's best validation accuracy was 33.33% on three samples, but its best and final test accuracies were zero.

Each scalar appears as the correct answer for only one point. When that example is held out, the model never sees either that input point or that scalar as a correct training answer. Training still adjusts the output scores, but it provides no example of when the missing answer should be chosen. Because the inputs are arbitrary point labels, there is also no coordinate information to help the model infer the missing relationship. This explains a weakness of **this experiment’s setup**, rather than proving that all neural-network approaches must fail.

![MLP discrete-log training reaches perfect accuracy while validation stays near zero](docs/figures/discrete_log_mlp_p17.png)

*Discrete-log figure A. R15: MLP on p=17. Training accuracy reaches 100%, but final validation and test accuracy are both 0%. Copied unchanged from the run’s `training_history.png`.*

![Transformer discrete-log training memorizes examples without sustained validation improvement](docs/figures/discrete_log_transformer_p97.png)

*Discrete-log figure B. R18: Transformer on p=97, using a subgroup of 23 points. Training accuracy reaches 100%, but final validation and test accuracy are both 0%. Copied unchanged from the run’s `training_history.png`.*

#### Why a DNN is unlikely to solve practical discrete logarithms

The key difference is between **learning a small lookup table** and **finding a shortcut that works for almost any secret key**. A deep neural network (DNN) can memorize the small examples used here. That does not make it a practical way to recover private keys on a securely chosen cryptographic curve.

- **The number of possible keys is enormous.** A subgroup with roughly $2^{256}$ possible scalars cannot be covered by a training set or a lookup table. This project’s one-output-per-scalar classifier would also need roughly $2^{256}$ output scores. Predicting the key as bits would avoid that particular size problem, but would not by itself solve the underlying mathematical problem.
- **More examples are not automatically a shortcut.** It is easy to generate training pairs by choosing k and computing Q=kG. The hard part is learning how to reverse that operation for a new Q. Nearby point IDs have no useful numerical relationship, and ordinary distance between coordinates does not give a simple rule for how close their secret scalars are. Modular arithmetic and repeated group operations make this very different from fitting a smooth trend through data.
- **Memorizing examples does not cover unseen keys.** A realistically sized dataset contains a negligible fraction of the possible keys. To succeed reliably, a model would need to learn a broadly useful method for reversing scalar multiplication, not just remember known pairs. Merely having enough capacity to represent a function does not tell us how to learn it with feasible data and computation.
- **An approximate key is not enough.** The answer must satisfy kG=Q exactly, modulo the subgroup order. Getting most bits right or predicting a nearby integer is not the same as recovering the private key, although useful partial information could reduce the remaining search.

This is the connection to **why elliptic curve cryptography works**: computing a public key Q=kG is efficient, while recovering a well-chosen private key from Q is believed to be computationally impractical on classical computers. For scale, NIST assigns P-256 approximately 128 bits of classical security—an expected attack cost on the order of $2^{128}$ work, not merely 128 steps. That is a security estimate, not a proof that every possible algorithm must take that long. See [NIST SP 800-186](https://csrc.nist.gov/pubs/sp/800/186/final).

The supported conclusion is therefore that **ordinary supervised DNNs are unlikely to solve cryptographic-size elliptic curve discrete logarithms with feasible resources**. It would be too strong to call the problem mathematically unsolvable or to claim these tiny experiments prove that neural networks can never help. A genuinely efficient, general method for recovering k—including a learned one—would challenge the hardness assumption behind ECC. Conversely, learning addition or decrypting with an already-known k does not challenge that assumption. Secure implementations, key generation, and the rest of the protocol matter too; the discrete-log assumption alone is not a complete security guarantee.

### Experiment 8: Neural ElGamal decryption

**Question:** Can learned addition execute a longer mathematical computation? `neural_addition()` classifies a pair of point IDs. `neural_scalar_multiplication()` substitutes it into double-and-add, and `neural_decrypt()` performs:

```text
S_hat = neural_double_and_add(private_key, C1)
T = exact_curve_negation(S_hat)
M_hat = neural_addition(C2, T)
```

The private key is known, and ordinary Python code decides which additions and doublings to perform. Negation, encryption, point dictionaries, and text encoding remain exact. The network replaces point addition, including doubling. It does not infer the private key.

The separate evaluation R14 loaded R8's best checkpoint at epoch 15,000. Saved results report **100% held-out addition test accuracy**, **100% randomized decryption accuracy**, **100% recovered-point accuracy**, and successful exact text recovery. Its `recovered_message.txt` matches [books/P_and_P_chapter_1.txt](books/P_and_P_chapter_1.txt) byte-for-byte: **4,882 UTF-8 bytes**, encoded as **9,764 points**. R6's older best-checkpoint decryption evaluation also recovered the same chapter. The full text [books/Pride_and_P.txt](books/Pride_and_P.txt) is present, but the verified recovery claim concerns Chapter 1 only.

![All ordered additions correct for the successful adaptive checkpoint](docs/figures/perfect_addition_heatmap.png)

*Figure 6. R8's saved addition heatmap: all 361 ordered pairs are correct. Source: `addition_heatmap.png`.*

### Experiment 9: Error propagation

**Question:** How reliable is a composite algorithm when its elementary operation is imperfect? The saved `runs/error_propagation/run_1/` experiment evaluated **25 checkpoints**, including two MLP and 23 Transformer checkpoints. It measured all 361 ordered additions and reused the same 1,000 randomized decryption samples, seed 42, G=(5,1), on CPU.

The script balances architecture/checkpoint-type groups and chooses positions across their saved training/validation accuracy scores. Best, final, and periodic snapshots are included. The selection score is only an estimate; the plotted addition accuracy is measured directly. Checkpoints share training runs and sometimes the same epoch, so these do not represent 25 separately trained models.

| Checkpoint | Overall addition | Neural decryption |
|---|---:|---:|
| R0 final, epoch 10,000 | 39.89% | 7.4% |
| R1 final, epoch 10,000 | 39.89% | 8.5% |
| R2 best, epoch 19,879 | 86.43% | 27.9% |
| R4 best, epoch 9,199 | 90.03% | 42.6% |
| R5 best, epoch 9,823 | **99.45%** | **73.0%** |
| R8 best, epoch 15,000 | 100% | 100% |

![Measured addition versus decryption accuracy with independent-error references](docs/figures/error_propagation.png)

*Figure 7. Existing error-propagation scatter plot, copied from `runs/error_propagation/run_1/error_propagation.png`. Points can overlap.*

If n operations each succeed independently with the same probability a, then

$$
P(\text{all operations correct})=a^n.
$$

The plot includes $y=x$ and independent-error reference curves $y=x^n$ for n=3, 5, and 7. They are **not exact predictions of decryption accuracy**. Double-and-add has a variable number of calls; their inputs do not sample the addition table uniformly. Some operations may matter much more than others, systematic errors can be correlated, and a correct final answer can occasionally occur despite an intermediate error. These are plausible explanations for the disproportionate degradation, not mechanisms established through operation-level tracing in this project.

### Experiment 10: Fourier and SVD embedding analysis

**Question:** Did generalization coincide with a representation related to the cyclic group structure? The saved `runs/embedding_analysis/run_1/` analysis covers **16 trained checkpoints and two random baselines**, concentrating on R8's adaptive, commutative run, with R0's memorizing MLP and an R10 checkpoint for comparison. It performs no training.

For p=17, A=B=2, the 19-point group is cyclic. With generator G=(0,6), the script reorders rows using the checkpoint's mappings as the identity, G, 2G, …, 18G. These scalar indices are **not the arbitrary point IDs**. A Fourier character satisfies

$$
\chi_m(k)=e^{2\pi i mk/19},\qquad \chi_m(k+j)=\chi_m(k)\chi_m(j).
$$

The script subtracts the mean embedding vector and computes the SVD of the centered matrix. It uses the first two or three singular components for projections, and squared singular values for explained variance. Original points are never normalized onto a circle.

An orthonormal NumPy FFT runs along the group-element axis. Energy is the sum of squared coefficient magnitudes across embedding dimensions, divided by total energy. Combining frequencies m and 19−m gives nine nonzero pairs. The uniform reference assigns 1/9 to each pair; seeded, newly initialized models provide empirical baselines.

| Snapshot | Validation accuracy | Top pair energy | Top two | Top three |
|---|---:|---:|---:|---:|
| Random embeddings | Not evaluated | 12.50% | 24.90% | 37.09% |
| R0 MLP, epoch 10,000 | 0% | 13.54% | 26.24% | 38.59% |
| R8 Transformer, epoch 1,000 | 0% | 13.46% | 25.61% | 37.55% |
| R8, epoch 5,000 | 6.35% | 33.61% | 60.18% | 71.91% |
| R8, epoch 7,000 | 92.06% | 32.87% | 63.49% | 88.22% |
| R8 final, epoch 15,000 | 100% | 31.95% | 62.47% | **86.92%** |
| R10 periodic, epoch 30,000 | 100% | 53.21% | **98.51%** | 98.96% |

![Original SVD projections before and after grokking](docs/figures/embedding_svd.png)

*R8 at epochs 1,000 and 15,000. Neither original 2D projection forms a simple circle in scalar order.*

![Fourier spectra before and after grokking](docs/figures/embedding_fourier.png)

*R8's final strongest pairs are 7, 8, and 2, containing 31.95%, 30.52%, and 24.46% of energy. R10's strongest pairs are 6 and 8. Frequency labels depend on the generator.*

![Fourier concentration over training](docs/figures/embedding_concentration.png)

![Validation accuracy and Fourier concentration](docs/figures/embedding_accuracy.png)

*All time-series comparisons use R8 only. Fourier concentration grows before perfect validation, but is not monotonic: top-three energy reaches 89.59% at epoch 8,000 and ends at 86.92% while validation remains perfect.*

Retaining only the strongest frequency pairs, zeroing the other coefficients, and applying the inverse FFT measures reconstruction quality. Relative Frobenius error is the norm of the residual divided by the norm of the original centered matrix. R8's final errors for one/two/three pairs are **0.825 / 0.613 / 0.362**. R10's two-pair error is **0.122**. Energy captured and relative norm error are different quantities; the latter equals the square root of the omitted energy fraction.

![Fourier reconstruction error](docs/figures/embedding_reconstruction.png)

![MLP Transformer and random embedding comparison](docs/figures/embedding_comparison.png)

*The two seeded random embedding baselines coincide because their embedding dimensions and initialization seeds match. They are not independent random trials or recovered original training initializations.*

**Interpretation and limitations.** Multiple Fourier modes can occupy several dimensions: R8's first two SVD components explain only 36.49% of variance, versus 87.66% for its first six. Its original 2D angular group-law RMS error is 1.225, and R10's is 1.180; an exact character would give zero. Thus the angular check does not establish a clean group representation in that projection. The script tests all 361 pairs after removing the identity's angular offset, compares all nonzero characters (including reflections), and flags near-zero radii as unreliable. Zero-energy inputs receive zero spectra and undefined angular metrics.

Concentration on a few group characters is evidence consistent with learned algebraic structure, not proof of the network's full addition algorithm. Fourier-filtered plots deliberately impose restricted frequencies: a circle in those reconstructions is not independent evidence. These observations allow negative results and do not establish causation or a universal concentration threshold.

#### Running embedding analysis

From the repository directory, with existing local addition checkpoints:

```bash
.venv/bin/python embedding_analysis.py
# Optional explicit selection settings:
.venv/bin/python embedding_analysis.py --runs_dir runs --num_checkpoints 16 --seed 42
```

| Argument | Default | Meaning |
|---|---|---|
| `--runs_dir` | Script directory's `runs/` | Search saved experiment directories |
| `--num_checkpoints` | 16 | Trained-checkpoint budget, minimum 7; up to two random baselines are additional |
| `--seed` | 42 | Random baseline initialization seed |

Selection uses saved histories, prioritizing the commutative adaptive Transformer and choosing observed validation levels plus epoch coverage. Fewer checkpoints are used if insufficient eligible files exist. The current CLI restricts analysis to p=17, A=B=2. Numerical helpers support other small odd-order cyclic groups, but the experiment discovery would need extending. Device selection is automatic; the FFT and SVD run in NumPy on CPU. Plotting uses the nonblocking Agg backend. Sage is not required for this script's enumerated generator check.

Each invocation creates a fresh `runs/embedding_analysis/run_N/` containing:

- `results.csv`: checkpoint metadata, saved accuracies, energy concentration, SVD variance, reconstruction errors, and angular consistency/character-fit metrics.
- `experiment.json`: curve, generator, seed, device, selection, baseline configurations, and interpretation notes.
- Per-checkpoint directories: original 2D/3D SVD plots, spectra, explicitly labeled Fourier-filtered plots, `metrics.json`, and `arrays.npz` with centered embeddings, coefficients, spectra, singular values, reconstructions, and scalar-to-ID ordering.
- Eight combined figures: SVD and Fourier before/after comparisons, concentration over time, accuracy alongside concentration, concentration versus accuracy, group-law error over time, reconstruction errors, and architecture comparisons.

Existing checkpoints and experimental outputs are not overwritten. See [REPORT.md](REPORT.md) for the project narrative.

## Key findings

- The tested MLPs memorized addition examples but did not generalize usefully to held-out pairs.
- Transformers exhibited delayed generalization under suitable settings. Strong weight decay helped in tested cases but did not ensure stability.
- Perfect test checkpoints persisted after removing reversed-pair leakage at 65%, 75%, and 85% training coverage; the tested 40% commutative run failed.
- Adaptive LR substantially stabilized the p=17 run, while larger-curve results show that residual failures remain possible.
- Separately trained models learned addition within multiple small curves. Transfer between curves was not demonstrated.
- The discrete-log models memorized their training pairs but did not learn to recover scalars for unseen points.
- Perfect addition supported successful neural decryption with a known key, including exact chapter recovery.
- High average addition accuracy alone was insufficient to guarantee reliable decryption.
- Generalized embeddings concentrated energy in a few group Fourier modes; original 2D projections did not establish an exact circular representation.

## Installation and environment

### Project Python environment

The inspected environment uses **CPython 3.12.0** in a standard venv. Use Python 3.12 for the recorded setup; source annotations require at least Python 3.10, but older versions were not validated with these dependencies. Clone the repository:

```bash
git clone https://github.com/isaacscottirwin/DNN_EllipticCurve_Grokking.git
cd DNN_EllipticCurve_Grokking
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) pins the inspected environment, including PyTorch 2.15.0, NumPy 2.5.5, Matplotlib 3.11.2, scikit-learn 1.9.1, gmpy2 2.3.2, pytest 9.2.0, and ipykernel 7.4.0. It includes additional installed packages beyond the core runtime imports. Scikit-learn supplies PCA; gmpy2 supplies primality testing. The venv already installed locally was verified; **a fresh installation from these pins was not performed as part of this documentation audit**, and wheel availability can vary by platform.

### Separate SageMath installation

Keep SageMath separate from the project venv. The project launches `sage -python` through `subprocess`; it does not import Sage into the venv. Do not use an ordinary `pip install sage` as a substitute.

For macOS, the recorded working setup is the standalone SageMath 10.9 app and its command-line launcher. Follow the [official macOS download page](https://www.sagemath.org/download-mac) to the signed app distribution, install the app and supplied launcher, and ensure `sage` is on PATH. The local app is `/Applications/SageMath-10-9.app` and its launcher is `/opt/homebrew/bin/sage`. These are machine-specific paths. An earlier Homebrew cask extraction failed locally; that installation route is not claimed to have succeeded.

A cross-platform alternative for Linux/macOS is a separate Conda environment, following the [official Sage conda-forge installation instructions](https://doc.sagemath.org/html/en/installation/conda.html). With Conda already installed:

```bash
conda create -n sage -c conda-forge sage
conda activate sage
export SAGE_EXECUTABLE="$CONDA_PREFIX/bin/sage"
conda deactivate
source .venv/bin/activate
```

This alternative is documented upstream but was not installed or tested locally. `SAGE_EXECUTABLE` must be one executable path, not a command such as `conda run ...`. If omitted, it defaults to `sage`. The external Sage process may use its own Python version.

Verify both environments:

```bash
python -c 'import torch, numpy, gmpy2; print(torch.__version__, numpy.__version__)'
"${SAGE_EXECUTABLE:-sage}" -python -c 'from sage.all import EllipticCurve, GF, version; print(version()); print(EllipticCurve(GF(17), [2,2]).cardinality())'
python -c 'from ecc import EllipticCurve; E = EllipticCurve(2,2,17); print(E.curve_order(), E.point_order((5,1)))'
# Expected curve and point orders in the last command: 19 19
python check_env.py
```

SageMath 10.9 imports and the p=17 curve order were verified locally during this audit. `SAGE_TIMEOUT` defaults to 300 seconds per order calculation and may be raised for expensive calculations. Generator selection starts a Sage process for each candidate point; this startup overhead can be noticeable even on small curves. Pure addition training does not require Sage order calculations; discrete-log generation, cryptographic setup, and real order tests do.

### Hardware and tests

`main.py` selects CUDA first, then Apple Silicon MPS, then CPU. There is no CLI device override. `check_env.py` reports the device and tests a tiny matrix multiplication and neural-network backward pass. `error_propagation.py` deliberately uses CPU with one thread.

For CUDA, install the appropriate PyTorch build using the [official installation selector](https://pytorch.org/get-started/locally/), matching the pinned version where available. Do not copy a macOS venv to another machine. CUDA execution and a fresh Linux installation were not verified here. On Windows, a Linux environment such as WSL is the practical route for these shell commands and Sage; it was not tested locally.

```bash
python -m pytest -q                         # Fast suite; Sage tests excluded by default
python -m pytest -q -o addopts=''            # Complete suite, including external Sage tests
python -m pytest -m sage tests/test_ecc_orders.py -v
```

The fast suite passed **56 tests** on 2026-12-09 (five Sage tests deselected). Tests cover fixed mathematical vectors, encryption and encoding, dataset splits, deterministic neural-operation mocks, tiny model/training/checkpoint checks, resume behavior, adaptive LR, evaluation output isolation, plots, and the error-propagation pipeline. Real Sage tests include small-curve and published large-curve order checks. No convergence test or long experiment is run by the fast suite.

## Running the experiments

Commands below assume the repository root and an activated venv. They use supported arguments and saved configurations. Defaults A=B=2, embedding dimension 32, width 128, two layers, four heads, and dropout 0.0 are left implicit where unchanged. Runs can take substantial time; larger curves have more data, minibatches, and plotting work.

For nonblocking plotting, prefix a command with `MPLBACKEND=Agg` or export it once. The error-propagation script already selects that backend. These examples are instructions, not experiments launched during the README rewrite.

### 1. Quick addition smoke run

Use a separate output root to keep a small check separate from research results:

```bash
MPLBACKEND=Agg python main.py --experiment addition --model mlp \
    --num_epochs 1 --checkpoint_interval 0 --output_dir runs/smoke
```

### 2–4. MLP, baseline Transformer, and strong weight decay

```bash
# R0: MLP baseline; use --weight_decay 1.0 for R1.
MPLBACKEND=Agg python main.py --experiment addition --model mlp \
    --p 17 --num_epochs 10000 --train_fraction 0.4 --weight_decay 0.01 --seed 42

# R3: Transformer baseline.
MPLBACKEND=Agg python main.py --experiment addition --model transformer \
    --p 17 --num_epochs 10000 --train_fraction 0.4 --weight_decay 0.01 --seed 42

# R5: stronger weight decay, periodic snapshots every 500 epochs.
MPLBACKEND=Agg python main.py --experiment addition --model transformer \
    --p 17 --num_epochs 10000 --train_fraction 0.4 --weight_decay 1.0 \
    --checkpoint_interval 500 --seed 42
```

For R4 use weight decay 0.5. For R2 use weight decay 1.0, `--learning_rate 0.0003`, and `--num_epochs 20000`. For the longer R6 random split, use weight decay 1.0, `--batch_size 512`, and `--num_epochs 30000`.

### 5. Commutativity-aware addition

```bash
# R9; use fractions 0.4, 0.75, or 0.85 for R7, R10, or R11.
MPLBACKEND=Agg python main.py --experiment addition --model transformer \
    --p 17 --num_epochs 30000 --train_fraction 0.65 --weight_decay 1.0 \
    --batch_size 512 --split_mode commutative --checkpoint_interval 1000 --seed 42
```

### 6. Successful adaptive experiment

```bash
# R8
MPLBACKEND=Agg python main.py --experiment addition --model transformer \
    --p 17 --num_epochs 15000 --train_fraction 0.65 --weight_decay 1.0 \
    --batch_size 512 --split_mode commutative --checkpoint_interval 1000 \
    --adaptive_lr --seed 42
```

### 7. Larger curve

```bash
# R13; use --p 31 for R12.
MPLBACKEND=Agg python main.py --experiment addition --model transformer \
    --p 97 --num_epochs 20000 --train_fraction 0.65 --weight_decay 1.0 \
    --batch_size 512 --split_mode commutative --checkpoint_interval 1000 \
    --adaptive_lr --seed 42
```

### 8. Discrete logarithms

```bash
# R17; substitute --model mlp and/or --p 97 for the other discrete-log runs.
MPLBACKEND=Agg python main.py --experiment discrete_log --model transformer \
    --p 17 --num_epochs 5000 --train_fraction 0.7 --weight_decay 1.0 \
    --batch_size 512 --split_mode random --seed 42
```

### 9–13. Checkpoint evaluation, resume, and neural decryption

Checkpoints are gitignored and are not guaranteed to accompany a clone. First generate R8 with command 6, or obtain its saved checkpoint. Set this variable to the actual directory; if training used a different `--output_dir`, adjust it:

```bash
ADAPTIVE_RUN='runs/addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.65_epochs15000_seed42_commutative_adaptive_lr'

# Evaluate the selected checkpoint without training.
MPLBACKEND=Agg python main.py --experiment addition --model transformer \
    --p 17 --train_fraction 0.65 --weight_decay 1.0 --batch_size 512 \
    --split_mode commutative --adaptive_lr --num_epochs 15000 \
    --checkpoint "$ADAPTIVE_RUN/best_checkpoint.pt"

# Resume the final checkpoint to a TOTAL of 20000 epochs, not 20000 more.
# This intentionally updates the original run; use only when continuing it.
MPLBACKEND=Agg python main.py --experiment addition --model transformer \
    --p 17 --train_fraction 0.65 --weight_decay 1.0 --batch_size 512 \
    --split_mode commutative --adaptive_lr --num_epochs 20000 \
    --checkpoint "$ADAPTIVE_RUN/checkpoint.pt" --resume

# Neural decryption of a custom message, with the known private key.
MPLBACKEND=Agg python main.py --experiment decryption --model transformer \
    --p 17 --train_fraction 0.65 --weight_decay 1.0 --batch_size 512 \
    --split_mode commutative --adaptive_lr --num_epochs 15000 \
    --checkpoint "$ADAPTIVE_RUN/best_checkpoint.pt" --message 'Hello from BYU!'

# File-based decryption and the verified Chapter 1 recovery setup, R14.
# Replace the supplied book path with your own UTF-8 file for custom text.
MPLBACKEND=Agg python main.py --experiment decryption --model transformer \
    --p 17 --train_fraction 0.65 --weight_decay 1.0 --batch_size 512 \
    --split_mode commutative --adaptive_lr --num_epochs 15000 \
    --checkpoint "$ADAPTIVE_RUN/best_checkpoint.pt" \
    --message_file books/P_and_P_chapter_1.txt --num_decryption_samples 1000 --seed 42
```

Evaluation and decryption without `--resume` write separate, numbered output directories. Resume reuses the source directory and optimizer state. To reproduce a specific historical checkpoint, do its evaluations before continuing that run: resume can replace its best and final checkpoints.

### 14–15. Error propagation and complete tests

```bash
python error_propagation.py --num_checkpoints 25 --seed 42
python -m pytest -q -o addopts=''
```

The error-propagation script reconstructs models from saved configuration. It requires existing addition checkpoints and Sage for cryptographic setup; it does not train or recover text. To reproduce the historical 25-point selection exactly, the same checkpoint inventory is needed. With fewer checkpoints it evaluates fewer; adding runs can change the selection. The saved `experiment.json` records the actual selected paths.

## Command-line reference

### `main.py`

| Argument | Type | Default | Values / constraints | Purpose |
|---|---|---|---|---|
| `-h`, `--help` | Flag | Off | Exits after help | Show CLI usage |
| `--experiment` | str | `addition` | `addition`, `discrete_log`, `decryption` | Select workflow |
| `--model` | str | `mlp` | `mlp`, `transformer` | Architecture |
| `--p` | int | `17` | Prime, greater than 3 | Field modulus |
| `--A` | int | `2` | Must give nonsingular curve with B,p | Linear coefficient |
| `--B` | int | `2` | Must give nonsingular curve with A,p | Constant coefficient |
| `--embedding_dim` | int | `32` | Positive; divisible by heads for Transformer | Point embedding width |
| `--hidden_dim` | int | `128` | Positive | MLP / encoder feedforward width |
| `--num_layers` | int | `2` | Nonnegative for MLP; use positive for Transformer | Hidden or encoder layers |
| `--num_heads` | int | `4` | Positive divisor of embedding width | Transformer attention heads |
| `--dropout` | float | `0.0` | In [0,1]; Transformer only | Encoder dropout |
| `--learning_rate` | float | `0.001` | Nonnegative, as accepted by AdamW | Initial optimizer LR |
| `--adaptive_lr` | Flag | `False` | Two fixed reductions when enabled | Trigger at perfect validation, then +1000 epochs |
| `--weight_decay` | float | `0.01` | Nonnegative | AdamW decay |
| `--train_fraction` | float | `0.4` | Strictly between 0 and 1; all splits nonempty | Training sample/group fraction |
| `--batch_size` | int | `64` | Positive | Training/evaluation loader batch size |
| `--num_epochs` | int | `10000` | Positive; on resume ≥ completed epochs | Total epoch target |
| `--seed` | int | `42` | Use a NumPy-compatible nonnegative seed | Python, NumPy, Torch, and splitting seed |
| `--split_mode` | str | `random` | `random`, `commutative`; latter not for discrete log | Split policy |
| `--num_decryption_samples` | int | `1000` | Positive | Randomized decryption evaluation size |
| `--log_interval` | int | `100` | Positive | Print metrics every interval and final epoch |
| `--message` | str | `Hello world!` | UTF-8 encodable text | Text to encrypt and recover |
| `--message_file` | str/path | `None` | Existing readable UTF-8 file | Overrides `--message` |
| `--checkpoint` | str/path | `None` | Compatible project checkpoint | Load model, optimizer, configuration, mappings, history |
| `--resume` | Flag | `False` | Requires `--checkpoint` | Continue training in source directory |
| `--checkpoint_interval` | int | `1000` | ≥0; 0 disables periodic saves | Absolute epoch interval |
| `--output_dir` | str/path | `runs` | Writable directory | New-run/evaluation output root |

Some shape constraints are enforced by PyTorch rather than argparse. Both addition and decryption use addition datasets. Text evaluation is skipped when the selected subgroup has fewer than 16 points.

Checkpoint loading does **not** automatically rebuild `main.py` arguments from configuration. Supply compatible architecture, p/A/B, widths, layers, train fraction, seed, and split mode; Transformer heads/dropout are checked too, and discrete-log loading checks G. Point mappings must match. Missing split mode in older checkpoints means `random`; missing adaptive-LR flag means disabled. Resume must use the saved adaptive mode. The saved optimizer restores LR and weight decay, so passing new CLI values does not reset them on resume. Batch size and initial optimizer hyperparameters are not all enforced as configuration matches; keep them consistent for faithful reproduction.

### `error_propagation.py`

| Argument | Type | Default | Purpose |
|---|---|---|---|
| `-h`, `--help` | Flag | Off | Show usage |
| `--runs_dir` | Path | `runs` beside the script | Recursively discover saved checkpoints |
| `--num_checkpoints` | int | `25` | Positive requested count, capped by available candidates |
| `--seed` | int | `42` | Shared randomized decryption dataset seed |

This script fixes p=17, A=B=2, G=(5,1), 361 addition samples, 1,000 decryption samples, and CPU execution. It filters for saved `experiment="addition"` configurations and requires the saved point-ID mappings to equal the generated mappings. Its seed controls data, not checkpoint selection; selection is deterministic for a fixed inventory and saved histories.

## Programmatic usage

Run these snippets from the repository root with the project environment activated.

### Exact arithmetic

```python
from ecc import EllipticCurve

curve = EllipticCurve(A=2, B=2, p=17)
P, Q = (5, 1), (6, 3)
assert curve.is_point_on_curve(P)
assert curve.addition(P, Q) == (10, 6)
assert curve.scalar_multiplication(2, P) == Q
assert curve.addition(P, curve.negate(P)) is None
```

### Mathematical text encryption and recovery

This snippet requires the external Sage executable for constructor order checks:

```python
from ecc import EllipticCurve
from crypto import EllipticCurveElGamal

crypto = EllipticCurveElGamal(EllipticCurve(2, 2, 17), (5, 1))
private_key, public_key = crypto.generate_keys()
points = crypto.encode("Hello!")
ciphertext = [crypto.encrypt(P, public_key) for P in points]
recovered = [crypto.decrypt(C1, C2, private_key) for C1, C2 in ciphertext]
assert crypto.decode(recovered) == "Hello!"
```

### Addition dataset and grouped split

```python
from ecc import EllipticCurve
from data import generate_addition_data_set, split_addition_dataset

dataset, point_to_id, id_to_point = generate_addition_data_set(EllipticCurve(2, 2, 17))
train, validation, test = split_addition_dataset(dataset, train_fraction=0.65, seed=42)
assert len(dataset) == 361
assert (len(train), len(validation), len(test)) == (236, 63, 62)
```

### Load a trained model for neural addition

Use the R8 checkpoint generated above. `reconstruct_model()` reads its saved architecture; no optimizer is needed for inference:

```python
import torch
from error_propagation import reconstruct_model
from evaluate import neural_addition

path = ("runs/addition_transformer_p17_A2_B2_emb32_hidden128_layers2_"
        "lr0.001_wd1.0_fraction0.65_epochs15000_seed42_commutative_adaptive_lr/"
        "best_checkpoint.pt")
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
model = reconstruct_model(checkpoint)
prediction = neural_addition(model, (5, 1), (6, 3),
                             checkpoint["point_to_id"], checkpoint["id_to_point"],
                             torch.device("cpu"))
print(prediction)  # Exact target: (10, 6); learned accuracy depends on the checkpoint.
```

## Outputs and checkpoints

Fresh run names encode experiment, architecture, p/A/B, embedding and hidden widths, layers, initial LR, weight decay, training fraction, requested epochs, and seed. Commutative and adaptive runs append `_commutative` and `_adaptive_lr`.

| Artifact | Meaning |
|---|---|
| `checkpoint.pt` | Final training model and optimizer |
| `best_checkpoint.pt` | Validation-selected model; accuracy first, loss tie-breaker |
| `checkpoint_epoch_K.pt` | Periodic snapshot after absolute epoch K |
| `history.json` | Raw per-epoch train/validation loss and accuracy; `learning_rate` when adaptive is enabled |
| `results.json` | Final/loaded test metrics, separate `best` and `final` entries when available, optional decryption metrics |
| `training_history.png` | Accuracy/loss curves on logarithmic epoch axes |
| `embeddings.png` | Two-dimensional view of learned point vectors using principal component analysis (PCA) |
| `addition_heatmap.png` | Correct/incorrect predictions over the full addition table |
| `decryption_results.png` | Held-out addition test accuracy versus randomized decryption accuracy |
| `recovered_message.txt` | Decoded text when decoding succeeds; it may still be incorrect, so check the success flag |
| `error_propagation/run_N/results.csv` | Checkpoint path, architecture, epoch, fraction, decay, split mode, overall addition accuracy, decryption accuracy |
| `error_propagation/run_N/experiment.json` | Curve, generator, seed, sample counts, device, selection description, selected paths |
| `error_propagation/run_N/error_propagation.png` | Scatter plot and independent-error reference curves |

Training configuration is stored in each checkpoint's `model_config`; the normal training CLI does **not** create a separate configuration JSON. Checkpoints also contain `model_state_dict`, `optimizer_state_dict`, completed `epoch`, point mappings, and raw `history`. Earlier results JSON files predate best/final metadata and may contain only top-level test metrics.

Best-model thresholds are recovered from history; when resuming an earlier periodic checkpoint, an existing superior best snapshot is preserved. If an old checkpoint has history but no saved historical best weights, those weights cannot be reconstructed. Adaptive schedule settings are stored in configuration, and its progress is derived from validation history. The state of the random-number generators is not saved, so a resumed run may see batches in a different order from an uninterrupted run.

Evaluation without `--resume` creates a new directory under `--output_dir`, appending `_evaluation_epoch_K` and a numeric suffix if necessary. It records the absolute `source_checkpoint` and `checkpoint_epoch`; it reads a sibling best checkpoint for comparison but leaves the source directory untouched. Decryption uses the explicitly loaded model, not an automatic replacement with that sibling best model.

Resume intentionally writes into the checkpoint's source directory, preserving its name even if the total epoch target changes. **Fresh training runs are not automatically numbered:** repeating the same output name can overwrite artifacts, and names omit some settings such as heads/dropout/batch size. Use a distinct `--output_dir` for separate repetitions. Error-propagation runs always use new `run_N` subdirectories.

Current history/comparison plotting draws faint raw curves and thicker trailing averages over up to 100 epochs, aligned at the current epoch. Stored history is never smoothed. Older saved figures may predate this plotting update. Main plots call `plt.show()`; use `MPLBACKEND=Agg` for unattended execution.

## Repository structure

```text
DNN_EllipticCurve_Grokking/
├── README.md
├── REPORT.md                    # Final project narrative and selected figures
├── requirements.txt
├── pytest.ini
├── .gitignore
├── ecc.py                       # Exact finite-field curve arithmetic; Sage order bridge
├── crypto.py                    # Educational EC ElGamal and UTF-8 nibble encoding
├── data.py                      # Enumeration, point IDs, datasets, both split policies
├── model.py                     # MLP and Transformer classifiers
├── train.py                     # Epoch loops, validation, adaptive LR, checkpoints
├── evaluate.py                  # Neural addition, scalar multiplication, decryption, text
├── visualize.py                 # Histories, comparisons, embedding PCA, heatmaps, bars
├── main.py                      # Experiment CLI and checkpoint-compatible evaluation
├── error_propagation.py          # Saved-model comparison on common decryption samples
├── embedding_analysis.py        # Saved-embedding Fourier/SVD and group-law analysis
├── utils.py                     # Device selection helper
├── check_env.py                  # Environment/device and tiny computation checks
├── elgamal_toy.ipynb             # Interactive educational notebook
├── books/
│   ├── P_and_P_chapter_1.txt
│   └── Pride_and_P.txt
├── tests/                       # Mathematical, data, inference, CLI, checkpoint, plot tests
├── docs/
│   └── figures/                 # Copied training and embedding-analysis figures
└── runs/                        # Generated local artifacts; ignored by Git
    ├── <experiment directories>/
    ├── embedding_analysis/      # Numbered analysis outputs, if generated
    └── error_propagation/
        └── run_1/               # Historical CSV, metadata, and scatter plot, if available
```

`main.py` connects exact arithmetic and dataset generation to model construction, training, evaluation, and plotting. `evaluate.py` composes a trained addition classifier with the exact control flow and negation in `ecc.py`. The separate error-propagation script reuses those functions. The repository's ignore rules exclude `runs/`, `outputs/`, `*.pt`, `*.pth`, `checkpoints/`, venvs, and Python caches. Selected documentation figures are outside those ignored directories; a clone should not be assumed to contain trained weights or all source experiment files.

## Limitations and future work

The experiments use small addition tables, mostly one random seed (42), and comparisons that were not repeated enough to measure how much results vary between runs. Random-split runs contain reversed-pair leakage. Changing the grouped training fraction changes both how much the model sees and how many examples remain for testing. Curve comparisons differ in vocabulary size, parameter count, and optimizer updates per epoch.

Learning vectors for point labels does not tell the model how to calculate with coordinates, and those vectors cannot simply be reused for different point labels on a new curve. No model was shown to generalize to an unseen curve, larger field without retraining, or practical cryptographic group. In the discrete-log task, every held-out scalar is also an answer the model never sees as correct during training. Exact arithmetic here assumes valid inputs in several operations and has not been designed or audited for protecting real secrets; enumeration and the modular-inverse implementation are unsuitable for treating practical field sizes as a routine training task.

Optimization instability remains possible, even with adaptive reductions. The two-step schedule helped in the observed experiments, but it does not guarantee stable training. Error-propagation measurements average over a specific seeded distribution; they do not establish independent errors or uniformly reliable individual operations. Because an earlier evaluation overwrote some R6 output files, its original final-test results cannot all be verified.

Useful next steps include coordinate-based or arithmetic-aware representations, architectures with explicit algebraic structure, training across curves, larger fields, more seeds, matched optimizer-update budgets, principled schedules, embedding and attention analysis, tracing specific erroneous operations during decryption, and alternative discrete-log formulations that expose numerical structure. None of the present results demonstrate an ability to break practical cryptographic systems.

## References

These are mathematical learning resources, architectural foundations, and related research. Listing them does not imply that every work was read in full or that this project reproduces its methodology.

### Mathematical foundations

- Jeffrey Hoffstein, Jill Pipher, and Joseph H. Silverman. *An Introduction to Mathematical Cryptography*, second edition, 2014. See **Chapter 6, Elliptic Curves and Cryptography** for the mathematical background. [Springer](https://link.springer.com/book/10.1007/978-1-4939-1711-2) · [Authors' resource page](https://www.math.brown.edu/johsilve/MathCryptoHome.html).
- [NIST SP 800-186: Recommendations for Discrete Logarithm-based Cryptography](https://csrc.nist.gov/pubs/sp/800/186/final). Recommended curves and their estimated security strengths.
- [SageMath arithmetic-curves reference](https://doc.sagemath.org/html/en/reference/arithmetic_curves/). Documentation for the computational mathematics underlying the external order calculations.

### Architectural foundations

- Ashish Vaswani et al. (2017). [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). Self-attention and Transformer architecture; this project uses an encoder classifier rather than the original translation model.
- David E. Rumelhart, Geoffrey E. Hinton, and Ronald J. Williams (1986). [*Learning Representations by Back-Propagating Errors*](https://doi.org/10.1038/323533a0). A foundational account of backpropagation for multilayer networks.
- Ian Goodfellow, Yoshua Bengio, and Aaron Courville (2016). [*Deep Learning*](https://www.deeplearningbook.org/), especially **Chapter 6, Deep Feedforward Networks**, for MLPs and supervised learning foundations.

### Grokking and optimization

- Alethea Power et al. (2022). [*Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*](https://arxiv.org/abs/2201.02177). The delayed-generalization phenomenon motivating these experiments.
- Ilya Loshchilov and Frank Hutter. [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (2017 preprint; ICLR 2019). AdamW and its separation of weight decay from adaptive gradient updates.
- Vimal Thilak et al. (2022). [*The Slingshot Mechanism: An Empirical Study of Adaptive Optimizers and the Grokking Phenomenon*](https://arxiv.org/abs/2206.04817). Related work on cyclic optimizer behavior. The supplied [Apple Slingshot Effect page](https://machinelearning.apple.com/research/slingshot-effect) describes a later 2024 publication, *The Slingshot Effect: A Late-Stage Optimization Anomaly in Adam-Family of Optimization Methods*; it is not the same title as the 2022 paper. Neither mechanism was directly established by this project's measurements.

### Implementation documentation

- [PyTorch documentation](https://docs.pytorch.org/).
- [TransformerEncoderLayer API](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html), for attention, feedforward, normalization, and dropout behavior.
- [SageMath installation via conda-forge](https://doc.sagemath.org/html/en/installation/conda.html) and [macOS distribution](https://www.sagemath.org/download-mac).

## Sources for results and figures

The catalogue below gives the exact local directory identifiers behind the result tables. Paths are under `runs/`; they are intentionally shown as identifiers rather than links to files that may be absent from a clone. Configurations came from saved checkpoint metadata, metrics from results JSON and histories, and error-propagation values from the existing CSV. First-perfect epochs and stability statistics were computed from raw histories, not inferred from smoothed figures.

For R6, checkpoint-embedded history was used for the 30,000-epoch training discussion because the directory's standalone history was overwritten. Its 100% JSON results belong to the loaded best checkpoint at epoch 25,857. No experimental files were repaired or replaced during documentation.

<details>
<summary>Exact saved run identifiers</summary>

| ID | Directory |
|---|---|
| R0 | `addition_mlp_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd0.01_fraction0.4_epochs10000_seed42` |
| R1 | `addition_mlp_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.4_epochs10000_seed42` |
| R2 | `addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.0003_wd1.0_fraction0.4_epochs20000_seed42` |
| R3 | `addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd0.01_fraction0.4_epochs10000_seed42` |
| R4 | `addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd0.5_fraction0.4_epochs10000_seed42` |
| R5 | `addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.4_epochs10000_seed42` |
| R6 | `addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.4_epochs30000_seed42` |
| R7 | `addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.4_epochs30000_seed42_commutative` |
| R8 | `addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.65_epochs15000_seed42_commutative_adaptive_lr` |
| R9 | `addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.65_epochs30000_seed42_commutative` |
| R10 | `addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.75_epochs30000_seed42_commutative` |
| R11 | `addition_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.85_epochs30000_seed42_commutative` |
| R12 | `addition_transformer_p31_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.65_epochs20000_seed42_commutative_adaptive_lr` |
| R13 | `addition_transformer_p97_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.65_epochs20000_seed42_commutative_adaptive_lr` |
| R14 | `decryption_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.65_epochs15000_seed42_commutative_adaptive_lr_evaluation_epoch_15000` |
| R15 | `discrete_log_mlp_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.7_epochs5000_seed42` |
| R16 | `discrete_log_mlp_p97_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.7_epochs5000_seed42` |
| R17 | `discrete_log_transformer_p17_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.7_epochs5000_seed42` |
| R18 | `discrete_log_transformer_p97_A2_B2_emb32_hidden128_layers2_lr0.001_wd1.0_fraction0.7_epochs5000_seed42` |

</details>

| Copied figure | Original source |
|---|---|
| `docs/figures/mlp_memorization.png` | R0 / `training_history.png` |
| `docs/figures/transformer_grokking.png` | R5 / `training_history.png` |
| `docs/figures/commutative_instability.png` | R9 / `training_history.png` |
| `docs/figures/adaptive_stability.png` | R8 / `training_history.png` |
| `docs/figures/larger_curve_p97.png` | R13 / `training_history.png` |
| `docs/figures/perfect_addition_heatmap.png` | R8 / `addition_heatmap.png` |
| `docs/figures/discrete_log_mlp_p17.png` | R15 / `training_history.png` |
| `docs/figures/discrete_log_transformer_p97.png` | R18 / `training_history.png` |
| `docs/figures/error_propagation.png` | `runs/error_propagation/run_1/error_propagation.png` |

Verification limits: the local environment and saved artifacts were inspected, but no fresh dependency installation or new training experiment was performed. Historical hardware and exact repeatability are not fully recorded. The Sage arithmetic-reference landing page could not be retrieved by the documentation-checking tool, although the local Sage import/order check succeeded; its official URL is retained. The numerical findings above describe the supplied saved runs, not guaranteed outcomes of rerunning the commands.

Embedding analysis was checked on **2026-12-10** against `runs/embedding_analysis/run_1/results.csv`, `experiment.json`, and per-checkpoint `arrays.npz`. The six `embedding_*.png` documentation figures are unchanged copies of `svd_before_after.png`, `fourier_before_after.png`, `concentration_over_time.png`, `accuracy_and_concentration.png`, `reconstruction_errors.png`, and `architecture_comparison.png`, respectively (names: `embedding_svd`, `embedding_fourier`, `embedding_concentration`, `embedding_accuracy`, `embedding_reconstruction`, `embedding_comparison`). `commutative_75.png`, used in the report, is copied unchanged from R10’s `training_history.png`.
