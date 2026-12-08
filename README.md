# ECC grokking

Investigate grokking on the curve y² = x³ + 2x + 2 over F17 and F97.
The planned tasks are point addition and discrete logarithm prediction, using a
transformer and an MLP baseline. The project also explores educational encryption,
neural network-assisted decryption, and mathematical visualizations. All three
experiments use small educational elliptic curves, not production cryptographic
systems. Research code is intentionally left unimplemented.

## Project structure

```text
ecc-grokking/
├── ecc.py              # Elliptic curve arithmetic and group operations
├── crypto.py           # Educational ElGamal and decryption experiments
├── data.py             # Dataset generation and train/test splitting
├── model.py            # Transformer and MLP architectures
├── train.py            # Training/evaluation placeholder with --help
├── visualize.py        # Mathematical and experimental visualizations
├── utils.py            # Device selection and shared utilities
├── check_env.py         # Environment and GPU verification
├── requirements.txt    # Installed direct dependency versions
├── README.md
├── .gitignore
├── tests/
│   ├── test_ecc.py      # Future arithmetic tests
│   └── test_crypto.py   # Future encryption/decryption tests
├── datasets/           # Generated data and saved splits
├── plots/
│   ├── mathematics/    # Mathematical figures
│   └── experiments/    # Experiment figures
├── runs/               # Logs and checkpoints
└── .venv/              # Local Python environment (ignored by Git)
```

## Local setup (macOS)

From the parent directory:

```bash
cd ecc-grokking
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_env.py
python train.py --help
```

The environment has already been created on this computer; subsequent sessions
only need `cd ecc-grokking` and `source .venv/bin/activate`.
Use `deactivate` to leave the environment.
Scikit-learn is included for PCA and confusion matrices.

## Apple MPS and NVIDIA CUDA

`get_device()` chooses CUDA first, then Apple MPS, then CPU. The macOS PyTorch
package supports MPS on compatible Apple hardware. Do not install CUDA on macOS.
Future models and tensors can use:

```python
from utils import get_device

device = get_device()
# model = model.to(device)
# inputs = inputs.to(device)
```

On a remote Linux NVIDIA machine, create a separate environment (do not copy
`.venv`), then install the dependencies:

```bash
cd ecc-grokking
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
nvidia-smi
```

Use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/)
with Linux, Pip, Python, and a CUDA build compatible with the remote NVIDIA driver.
Run its installation command using `python -m pip`; this project only needs
`torch`, so omit `torchvision` and `torchaudio`. Add `--upgrade --force-reinstall`
to replace the existing torch build. The command will have this form (replace the
placeholder with the CUDA index URL supplied by the selector):

```bash
python -m pip install --upgrade --force-reinstall torch --index-url <CUDA_INDEX_URL>
python check_env.py
```

The requirements record the local versions. Choose the same PyTorch release on
the remote machine when a compatible CUDA build exists; otherwise record the
remote version separately. After choosing a remote build, avoid reinstalling the
local requirements over it. Confirm that the check reports CUDA available and
selects `cuda`. Remote CUDA execution has not been verified on this Mac.

## Planned log format

Future training logs will be CSV files in `runs/` with this header:

```csv
step,train_acc,test_acc,train_loss,test_loss,weight_norm
```

Logging and training are not implemented yet.

## Elliptic curve arithmetic

### SageMath order calculations

`EllipticCurve.curve_order()` returns the number of points over `F_p`, including
the point at infinity. `point_order(P)` returns the smallest positive integer
`n` with `nP = O`; `point_order(None)` returns 1. Finite points must be integer
coordinate pairs on the curve; coordinates are reduced modulo `p` and invalid
points raise `ValueError`.

These methods launch **a separate SageMath installation** using Python's
`subprocess` module and `sage -python`. Your existing `.venv` remains the project
interpreter; neither Conda nor importing `sage` into the virtual environment is
required. The implementation calls Sage's `EllipticCurve(GF(p), [A, B])`,
`cardinality()`, and point `order()` methods. Parameters and results travel as
decimal strings in JSON so cryptographic-size integers retain full precision.

On macOS (including Apple Silicon), install the standalone app using Homebrew:

```bash
brew install --cask sage
sage -python -c 'from sage.all import version; print(version())'
```

The cask also installs a command-line launcher and may request an administrator
password. The alternative is the signed app from the
[SageMath macOS releases](https://github.com/3-manifolds/Sage_macOS/releases),
linked by the [official download page](https://www.sagemath.org/download-mac).
Install its bundled command-line launcher package as well. SageMath is an
external dependency, not a package to add with `pip install sage`.

Local installation (2026-12-08): the Homebrew cask downloaded the official
SageMath 10.9 Apple Silicon disk image, but its extraction process failed with
temporary-directory permission errors. The standalone app was instead copied
to `/Applications/SageMath-10-9.app`, and the vendor's supplied `sage` launcher
was installed at `/opt/homebrew/bin/sage`. This is a manual app installation,
not a completed Homebrew cask installation. The launcher sets
`PYTHONDONTWRITEBYTECODE=1` to avoid adding Python cache files inside the signed
app bundle; the subprocess integration sets this too. The project `.venv` was
preserved.

If `sage` is not on your PATH, set `SAGE_EXECUTABLE` to the full executable path
(a single path, not a shell command). The existing arithmetic also requires
`gmpy2` in the project venv; if absent, install it with `.venv/bin/python -m pip
install gmpy2`. Installing SageMath does not supply venv dependencies.

Run from `ecc-grokking` using the existing environment:

```bash
source .venv/bin/activate
python -c 'from ecc import EllipticCurve; E = EllipticCurve(2, 2, 17); print(E.curve_order(), E.point_order((5, 1)))'
# Expected: 19 19
python -m pytest tests -v
```

Each finite order calculation starts a fresh Sage process, so there is startup
overhead. The methods accept arbitrary nonsingular short Weierstrass curves
over prime fields with `p > 3`, including 256-bit curves; there is no curve-name
lookup or hand-written point-counting algorithm. Runtime is not bounded by bit
length alone: point-order computation can require factoring the group order,
and arbitrary large inputs may be expensive. Calls time out after 300 seconds
by default; set `SAGE_TIMEOUT` to a larger positive number of seconds when needed.
Timeouts raise `TimeoutError`; a missing Sage executable or failed calculation
raises `RuntimeError`. Existing arithmetic methods are unchanged, including
their performance characteristics; only the two order methods use SageMath.

The decorator-free pytest tests in `tests/test_ecc_orders.py` compare small
curve orders with exhaustive enumeration and point orders with repeated
addition, and check published secp256k1 and P-256 orders from
[SEC 2](https://www.secg.org/sec2-v2.pdf). They also cover invalid inputs and
subprocess failures. Five integration tests explicitly skip if Sage is absent;
the remaining tests still run. Enumeration is used only as a tiny-field test
oracle. See the [Sage finite-field curve reference](https://doc.sagemath.org/html/en/reference/arithmetic_curves/sage/schemes/elliptic_curves/ell_finite_field.html)
for its built-in algorithms.

Verified locally on 2026-12-08 with Python 3.12 in the existing venv and external
SageMath 10.9: `python -m pytest tests -v` completed with **22 passed**, including
all five Sage integration tests and both 256-bit curve test vectors.

## Dataset generation

## Model architectures

## Experiments

### Experiment A: Elliptic Curve Point Addition

Train a transformer and MLP to predict the sum of two elliptic curve points.
Investigate memorization, generalization, and grokking.

### Experiment B: Elliptic Curve Discrete Logarithm

Train neural networks to predict the scalar k given G and Q = kG.
Investigate generalization to unseen examples.

### Experiment C: Neural Network-Assisted Decryption

Implement educational elliptic curve ElGamal encryption and decryption.
Use the trained point addition network from Experiment A to replace exact point
addition during legitimate decryption with a known private key.

Compare:

- Exact mathematical decryption.
- Neural network-assisted decryption.
- Direct neural network decryption with access to the private key.
- Direct neural network decryption without access to the private key.

Evaluate message recovery accuracy, point prediction accuracy, and error
accumulation. These are planned experiments; no models have been trained or
results generated by this setup.

## Mathematical visualizations

Planned in `visualize.py`: real and finite-field curves, geometric addition and
doubling, cyclic subgroups and point orders, addition-table heatmaps, and scalar
multiplication mappings. Save mathematical figures in `plots/mathematics/`.

## Encryption and decryption

Planned in `crypto.py`: key generation, simple message encoding and decoding,
and educational elliptic curve ElGamal encryption and decryption. Future tests
belong in `tests/test_crypto.py`; demonstrations belong in `visualize.py`.

## Neural network-assisted decryption

Experiment C will compare exact operations with learned point addition during
decryption using a known private key, alongside the two direct neural network
baselines. Visualization plans include decryption accuracy and error accumulation.

## Experimental results

Future figures in `plots/experiments/` will include training/testing accuracy
and loss, weight norm evolution, embedding PCA, and confusion matrices, plus
Experiment C comparisons. No experimental results are available yet.

## Ablations

## Results
