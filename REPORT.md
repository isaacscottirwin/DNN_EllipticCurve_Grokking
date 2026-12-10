# Learning Elliptic Curve Arithmetic with Deep Neural Networks

Isaac Irwin<br>
CS 474 — Deep Learning<br>
December 10, 2026

## 1. Introduction and Project Goals

I wanted to investigate whether neural networks could learn a mathematical operation rather than simply memorize examples. Elliptic curves were interesting because their arithmetic has a clear algebraic structure and is used in cryptography. Computing with points is efficient, while reversing scalar multiplication is believed to be difficult on appropriately chosen large curves.

My goals were to compare MLPs and Transformers, investigate memorization versus generalization, and use learned addition inside cryptographic computations. I was especially interested in **grokking**: a model first memorizes its training examples, then generalizes much later. After finding successful models, I also wanted to understand what their internal representations had learned.

## 2. Mathematics and Implementation

I started by implementing the curve arithmetic and encryption system before building the neural networks. A finite field modulo a prime p uses modular addition and multiplication; division means multiplying by a modular inverse. My curves have the form

$$
y^2=x^3+Ax+B\pmod{p}.
$$

Point addition uses a secant slope, while doubling uses a tangent slope. With all arithmetic in the field,

$$
\lambda=(y_Q-y_P)(x_Q-x_P)^{-1},\qquad
\lambda_{\mathrm{double}}=(3x_P^2+A)(2y_P)^{-1},
$$

$$
x_{P+Q}=\lambda^2-x_P-x_Q,\qquad
y_{P+Q}=\lambda(x_P-x_{P+Q})-y_P.
$$

I handled inverse points and the identity, the point at infinity, separately. Scalar multiplication kG means repeated addition, implemented efficiently with double-and-add. On my main curve, A=B=2 and p=17, the 19 points form a cyclic group: every point is a multiple of a generator. Recovering k from kG is the elliptic curve discrete logarithm problem.

For ElGamal, the public key is Q=kG. Encryption of a point M and decryption with the known private key follow

$$
C_1=rG,\qquad C_2=M+rQ,\qquad M=C_2-kC_1.
$$

I enumerated the curve points and computed every ordered addition pair, giving 361 examples for the 19-point curve. Each point received a categorical ID and a learned 32-dimensional embedding. The MLP concatenated two embeddings and used two hidden ReLU layers of width 128. The Transformer used two encoder layers, four attention heads, feedforward width 128, and mean pooling. Omitting positional embeddings made its predictions invariant to swapping the inputs, matching commutativity.

I used PyTorch, cross-entropy loss, and AdamW. SageMath supplied curve and point orders; my Python implementation performed the field arithmetic, group operations, and encryption.

## 3. Learning Elliptic Curve Addition

The MLP experiments established a clear baseline. With 40% training coverage, they reached perfect training accuracy quickly but finished with 0% test accuracy. Increasing weight decay from 0.01 to 1.0 did not fix this. The Transformer behaved differently: stronger weight decay produced much better generalization, often long after memorization. In the 10,000-epoch, weight-decay-1.0 run, training first became perfect at epoch 98, while validation improved much later.

![MLP memorization](docs/figures/mlp_memorization.png)

*Figure 1. MLP: fitting the training examples did not imply learning unseen additions.*

![Transformer grokking](docs/figures/transformer_grokking.png)

*Figure 2. Transformer with weight decay 1.0: delayed generalization under the original random split.*

I then realized that random splitting could leak mathematical information. If (P,Q) is in training and (Q,P) is in testing, the Transformer has effectively already seen the operation. I changed the split to keep both orders together and tried 40%, 65%, 75%, and 85% training coverage.

| Model / split | Training fraction | Weight decay | Best test | Final test |
|---|---:|---:|---:|---:|
| MLP / random | 40% | 0.01 | — | 0% |
| Transformer / random | 40% | 0.01 | — | 42.20% |
| Transformer / random | 40% | 1.0 | 99.08% | 94.50% |
| Transformer / commutative | 40% | 1.0 | 3.77% | 4.72% |
| Transformer / commutative | 65% | 1.0 | 100% | 27.42% |
| Transformer / commutative | 75% | 1.0 | 100% | 100% |
| Transformer / commutative | 85% | 1.0 | 100% | 0% |

*Best means selected by validation accuracy, with validation loss breaking ties; a dash means no saved best metric. Random runs shown here lasted 10,000 epochs; commutative runs lasted 30,000. These are exploratory comparisons, not a controlled parameter sweep.*

The 40% commutative run failed to generalize, but the higher-coverage runs produced perfect test checkpoints on unseen unordered pairs. This supported genuine held-out generalization within the fixed curve. It did not establish a universal training-data threshold, and the best-to-final differences exposed another problem.

![Commutative generalization at 75 percent coverage](docs/figures/commutative_75.png)

*Figure 3. The 75% commutative run ended with perfect test accuracy.*

## 4. Training Instability and Adaptive Learning Rates

I noticed repeated cycles of perfect validation accuracy, collapse, and recovery. Changing weight decay, using a lower constant learning rate of 0.0003, or increasing batch size from 64 to 512 did not consistently remove the problem. These changes also affected training duration and trajectories, so I could not isolate the cause. The behavior reminded me of the Slingshot Mechanism literature on adaptive optimizers, but I did not measure enough internal dynamics to identify that mechanism here.

My geometric intuition was that large steps might help explore the loss landscape, while smaller steps could refine a good solution once found. I added a simple schedule: start at 0.001, multiply by 0.1 after the first perfect validation epoch, then multiply by 0.1 again 1,000 epochs later. In the successful 65% commutative run, the new rates began at epochs 7,309 and 8,309. Validation remained perfect after the first trigger through epoch 15,000, and validation loss decreased from 0.3423 at the trigger to 0.1211 at the end. These were separate runs, not a controlled restart from identical weights.

![Constant learning rate instability](docs/figures/commutative_instability.png)

*Figure 4. Constant learning rate, 65% commutative coverage: repeated collapses.*

![Adaptive learning rate stability](docs/figures/adaptive_stability.png)

*Figure 5. Adaptive schedule, 65% coverage: stable perfect validation after epoch 7,308.*

I also trained separate models on larger curves. All three runs below used 65% commutative coverage, weight decay 1.0, batch size 512, and the adaptive schedule.

| Field p | Curve order | Ordered pairs | Parameters | Updates/epoch | Best / final test |
|---:|---:|---:|---:|---:|---:|
| 17 | 19 | 361 | 26,643 | 1 | 100% / 100% |
| 31 | 26 | 676 | 27,098 | 1 | 98.35% / 100% |
| 97 | 115 | 13,225 | 32,883 | 17 | 100% / 100% |

![Generalization on the larger curve](docs/figures/larger_curve_p97.png)

*Figure 6. The p=97 model generalized early in epoch terms, but still had later disturbances.*

The p=97 run first reached perfect validation at epoch 506, approximately 8,602 optimizer updates. That is comparable to 7,308 updates for p=17, despite very different epoch counts. Training and validation also became perfect close together on p=97, unlike the long memorization phase on p=17. The schedule improved stability but did not eliminate every later collapse on the larger curves.

## 5. Fourier Analysis of Learned Embeddings

After achieving generalization, I wanted to see what the embeddings contained. Since the main group is isomorphic to the integers modulo 19, I hypothesized that points might lie on a circle with an ordering consistent with addition. Fourier characters express this idea:

$$
\chi_m(k)=e^{2\pi i mk/19},\qquad
\chi_m(k+j)=\chi_m(k)\chi_m(j).
$$

I analyzed 16 saved checkpoints and two seeded random baselines. Using G=(0,6), I reordered embedding rows as the identity, G, 2G, through 18G, then subtracted the mean vector. SVD gave projections along directions of greatest variation. I also applied an orthonormal FFT along the group-element axis and measured each frequency's squared magnitude, combining conjugate pairs because the embeddings are real.

![Original SVD projections before and after grokking](docs/figures/embedding_svd.png)

*Figure 7. Original projections: scalar labels and consecutive group elements do not form a simple circle.*

The original SVD plots did not support my simple-circle hypothesis. The Fourier spectra were more informative. The early Transformer, memorizing MLP, and random embeddings had relatively spread-out spectra. After generalization, a few frequency pairs contained much more of the centered embedding energy.

| Embeddings | Epoch | Validation | Top two pairs | Top three pairs |
|---|---:|---:|---:|---:|
| Random baseline | 0 | — | 24.90% | 37.09% |
| Memorizing MLP | 10,000 | 0% | 26.24% | 38.59% |
| Adaptive Transformer | 1,000 | 0% | 25.61% | 37.55% |
| Adaptive Transformer | 5,000 | 6.35% | 60.18% | 71.91% |
| Adaptive Transformer | 7,000 | 92.06% | 63.49% | 88.22% |
| Adaptive Transformer | 15,000 | 100% | 62.47% | 86.92% |
| 75% commutative Transformer | 30,000 | 100% | 98.51% | 98.96% |

![Fourier spectra before and after grokking](docs/figures/embedding_fourier.png)

*Figure 8. Energy becomes concentrated in selected frequency pairs.*

The final adaptive model concentrated **86.92%** of its energy in pairs **7, 8, and 2**, in descending order. The other generalized Transformer concentrated **98.51%** in pairs **6 and 8**. Frequency labels depend on the generator; the important observation is concentration in a small set of group characters.

![Fourier concentration over epochs](docs/figures/embedding_concentration.png)

*Figure 9. Concentration develops gradually and is not strictly increasing.*

![Accuracy and Fourier concentration](docs/figures/embedding_accuracy.png)

*Figure 10. The black curve shows the dominant pair, alongside saved training and validation accuracy.*

At epoch 5,000, the adaptive model already had 71.91% of its energy in three pairs, although validation accuracy was only 6.35%. This suggests that structure developed before perfect generalization. Concentration later decreased slightly while validation stayed perfect, so the relationship was not a simple one-to-one trend.

Several modes can occupy several dimensions, making a 2D projection inadequate. The final adaptive model's first two SVD components explained only 36.49% of variance. Its angular group-law RMS error was still 1.225, where an exact character would give zero. I therefore found evidence of Fourier structure, not an exact circular representation in the original 2D projection.

![Fourier reconstruction errors](docs/figures/embedding_reconstruction.png)

*Figure 11. Relative error after retaining the strongest one, two, or three frequency pairs.*

Retaining selected FFT coefficients and transforming back measures how much of the original matrix those modes reconstruct. Relative Frobenius error was 0.362 with three pairs for the adaptive model and 0.122 with two pairs for the 75% model. A circle produced by filtering is constructed by that procedure; it is not separate evidence of a learned circle.

![MLP Transformer and random embedding comparison](docs/figures/embedding_comparison.png)

*Figure 12. Original projections and spectra across models; the two random embedding baselines coincide because their dimensions and seeds match.*

I found this the most interesting result: generalization coincided with representations concentrated on the group's Fourier characters. This is consistent with learning algebraic structure, but does not prove how attention and later layers use it to compute addition.

## 6. Neural Decryption and Error Propagation

I replaced exact addition inside double-and-add with neural predictions, then used that scalar multiplication in ElGamal decryption. The control flow, encryption, and point negation remained exact. The successful adaptive model recovered Chapter 1 of *Pride and Prejudice* byte-for-byte: 4,882 UTF-8 bytes encoded as 9,764 points.

To investigate reliability, I compared 25 existing checkpoints on all 361 ordered addition pairs and the same 1,000 seeded decryption samples. An independent-error reference is

$$
P(\text{all operations correct})=a^n.
$$

![Addition and decryption accuracy](docs/figures/error_propagation.png)

*Figure 13. The dashed and dotted curves are references, not exact predictions of decryption performance.*

One checkpoint got 359 of 361 additions right, or **99.45%**, but decrypted only **73%** of samples correctly. This overall addition accuracy includes training examples. Repeatedly composing a small number of wrong operations can have a large effect. Some inputs may occur especially often, and errors may be correlated; I did not trace every failure to establish which explanation dominates.

The discrete-log experiments were unsuccessful: the final MLP and Transformer models had 0% test accuracy on both tested fields. With categorical IDs, each held-out point also had a scalar answer never seen as a correct training target. This made the setup poor for generalization. It does not prove that every neural approach must fail. My decryption used the **known private key** and does not demonstrate an attack against modern elliptic curve cryptography.

## 7. Conclusion and What I Learned

I learned elliptic curve mathematics by implementing and testing it, then learned how different memorization can be from generalization. Fixing the split changed what I could reasonably claim. The instability experiments also showed that reaching a good solution once is different from maintaining it.

Fourier analysis was especially rewarding because it connected deep learning with linear algebra, signal processing, and abstract algebra. It revealed structure that a simple scatter plot missed. Neural decryption showed why small prediction errors matter when computations are composed.

These results are limited to small fixed curves and mostly one random seed. I would next try more seeds, larger curves, coordinate-based inputs, other architectures, and interventions inside the network to test whether the identified frequencies actually drive its predictions.

## 8. References

These references provide motivation and background; I am not claiming to have reproduced their experiments.

**Mathematical and architectural background**

- Hoffstein, Pipher, and Silverman, *An Introduction to Mathematical Cryptography*, Chapter 6. [Authors' resources](https://www.math.brown.edu/johsilve/MathCryptoHome.html).
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017): Transformer background.
- Rumelhart, Hinton, and Williams, [*Learning Representations by Back-Propagating Errors*](https://doi.org/10.1038/323533a0) (1986): backpropagation background.

**Motivation and related optimization work**

- Power et al., [*Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*](https://arxiv.org/abs/2201.02177) (2022): the delayed-generalization question.
- Loshchilov and Hutter, [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (ICLR 2019): AdamW background.
- Thilak et al., [*The Slingshot Mechanism*](https://arxiv.org/abs/2206.04817) (2022): related optimizer behavior, not a mechanism established here.

**Implementation and experimental sources**

- [PyTorch documentation](https://docs.pytorch.org/) and [SageMath arithmetic-curves documentation](https://doc.sagemath.org/html/en/reference/arithmetic_curves/).
- [Project methods and run catalogue](README.md#sources-for-results-and-figures). Figures 1–6 and 13 come from saved training/evaluation runs. Figures 7–12 and the embedding table come from `runs/embedding_analysis/run_1/`; decryption comparisons come from `runs/error_propagation/run_1/results.csv`. Numerical results were checked against saved artifacts on December 10, 2026. The README records an older overwritten evaluation history; this report does not treat it as final-training evidence.
