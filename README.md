# Emergence of Grid-like Representations with Conformal Normalization

This repository implements a faithful, modular PyTorch pipeline for the methodology in:

- Xu, Gao, Zhang, Wei, Wu. *Emergence of Grid-like Representations by Training Recurrent Networks with Conformal Normalization*.

The implementation focuses on:

- learning the position embedding `v(x)` on a `40 x 40` discretized `1m x 1m` environment
- learning a nonnegative place-cell readout `u(x')`
- learning heading-dependent recurrent dynamics `F(v(x), Δx)`
- enforcing conformal normalization explicitly for both linear and nonlinear recurrent models
- evaluating gridness, autocorrelation structure, Fourier peaks, manifold geometry, and path integration

## Repository layout

```text
models/
  conformal_models.py
training/
  losses.py
  trainer.py
analysis/
  grid_metrics.py
  manifold.py
  path_integration.py
  visualization.py
utils/
  io.py
  reproducibility.py
  spatial.py
train.py
evaluate.py
```

## Environment and data

- Arena size: `1m x 1m`
- Spatial discretization: `40 x 40`
- Place-cell kernel:
  - `A(x | x') = exp(-||x - x'||^2 / (2σ^2))`
  - `σ = 0.07`
- One-step displacement:
  - `Δr < 3` grid units
  - heading `θ ∈ [0, 2π]`
- The learned state is a population embedding `v(x) ∈ R^d`

The code uses a discretized spatial codebook for `v(x)` and `u(x')`, with bilinear interpolation to evaluate `v(x + Δx)` at continuous endpoints during dynamics training and recurrent rollout.

## Models

### Linear model

```text
v(x + Δx) = v(x) + Δr_normalized * B(θ) v(x)
Δr_normalized = s(v) * Δr / (||B(θ) v(x)|| + ε)
```

Default dimensionality:

- `d = 360`

### Nonlinear model

```text
v(x + Δx) = R(W v(x) + Δr_normalized * B(θ) v(x))
f(v, θ) = R'(W v) ⊙ B(θ) v
Δr_normalized = s(v) * Δr / (||f(v, θ)|| + ε)
```

Supported activations:

- `tanh`
- `gelu`

Default dimensionality:

- `d = 192`

### Conformal normalization

The implementation keeps conformal normalization explicit and numerically stable:

- `s(v)` is computed as the average directional-derivative norm over the discretized heading bank
- the denominator uses `ε` to avoid division by zero
- embeddings are normalized to a constant radius to keep the learned manifold bounded

## Loss

The trained objective is:

```text
L = L0 + λ1 L1
```

with

```text
L0 = E[(A(x|x') - <v(x), u(x')>)^2]
L1 = E[||v(x + Δx) - F(v(x), Δx)||^2]
```

and `u(x') ≥ 0` enforced through a `softplus` parameterization.

## Windows setup

Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

Activate in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate in Command Prompt:

```cmd
.\.venv\Scripts\activate.bat
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Training

### Faithful long run

Linear model:

```powershell
python train.py --model-type linear --device cuda --run-name linear_full
```

Nonlinear GELU model:

```powershell
python train.py --model-type nonlinear --activation gelu --device cuda --run-name nonlinear_gelu_full
```

Nonlinear Tanh model:

```powershell
python train.py --model-type nonlinear --activation tanh --device cuda --run-name nonlinear_tanh_full
```

Notes:

- The default training length is `100000` optimization steps.
- GPU is strongly recommended for long runs.
- CPU runs are supported, but expect substantially longer runtimes.

### Quick smoke run

```powershell
python train.py --model-type linear --quick-smoke --device cpu --run-name linear_smoke
python train.py --model-type nonlinear --activation gelu --quick-smoke --device cpu --run-name nonlinear_smoke
```

## Evaluation and visualization

After training, evaluate a checkpoint:

```powershell
python evaluate.py --checkpoint outputs\linear_full\best_model.pt --device cuda
```

This produces:

- firing-map panels
- autocorrelation plots
- Fourier spectra
- gridness histogram
- manifold visualization
- short-horizon and long-horizon path-integration figures
- JSON summaries of gridness and rollout metrics

## Outputs

Each run directory contains training outputs such as:

- `config.json`
- `environment.json`
- `training_history.json`
- `training_curves.png`
- `best_model.pt`

Each evaluation directory contains:

- `random_firing_maps.png`
- `top_units_autocorr_fft.png`
- `gridness_histogram.png`
- `manifold.png`
- `path_integration.png`
- `grid_analysis_summary.json`
- `evaluation_summary.json`

## Path integration test

The evaluation script rolls out recurrent dynamics from an initial encoded position and decodes position by:

```text
x_hat = argmax_x' <v_t, u(x')>
```

It reports:

- `30`-step rollouts
- `100`-step rollouts
- pure recurrent integration
- oracle re-encoding at each step for comparison

## Reproducibility

The code sets:

- Python, NumPy, and PyTorch seeds
- deterministic PyTorch settings when requested

Model configuration is saved with each checkpoint so evaluation recreates the exact environment and architecture used during training.

## Source notes

The implementation follows the methodology described in the paper and the paper’s reported experiment settings:

- `1m x 1m` arena
- `40 x 40` discretization
- linear `d = 360`
- nonlinear `d = 192`
- `σ = 0.07`
- one-step displacement less than `3` grid units

The paper also reports that the scaling factor `s` is taken as the average of `||f(v(x), θ)||` over heading directions. This repository implements that mechanism explicitly through a discretized heading bank.
