# ECC grokking

Investigate grokking on the curve y² = x³ + 2x + 2 over F17 and F97.
The planned tasks are point addition and discrete logarithm prediction, using a
transformer and an MLP baseline. Research code is intentionally left unimplemented.

## Project structure

```text
ecc-grokking/
├── ecc.py              # Elliptic curve arithmetic and group operations
├── data.py             # Dataset generation and train/test splitting
├── model.py            # Transformer and MLP architectures
├── train.py            # Training/evaluation placeholder with --help
├── utils.py            # Device selection and shared utilities
├── check_env.py         # Environment and GPU verification
├── requirements.txt    # Installed direct dependency versions
├── README.md
├── .gitignore
├── tests/
│   └── test_ecc.py      # Future arithmetic tests
├── datasets/           # Generated data and saved splits
├── plots/              # Experiment figures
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

## Dataset generation

## Model architectures

## Experiments

## Ablations

## Results
