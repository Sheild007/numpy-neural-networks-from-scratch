# Neural Networks from Scratch in NumPy

Building neural networks without any autograd library is the fastest way to understand what is actually happening during training. This project implements a 2-layer MLP for regression and a logistic regression classifier entirely in NumPy — every forward pass, every gradient, and every weight update is written by hand.

## What I Built

### Task 1 — MLP for Regression

A 2-layer fully connected network: `Input → Hidden (sigmoid) → Output (linear)`.

The key design choice was packing all parameters — W1, b1, W2, b2 — into a single flat `θ` vector. This makes the math cleaner: one gradient vector, one update step, and easy comparison against numerical gradient checks.

**Architecture**:
- Input layer: feature dimension of the dataset
- Hidden layer: 8 neurons, sigmoid activation
- Output: 1 neuron, linear (regression)
- Loss: MSE → `L = (1/2N) Σ (y - ŷ)²`

**Weight initialization comparison** — He, random (`× 0.01`), and zero init were all tested. Zero init is a known failure mode (all neurons receive identical gradients, symmetry never breaks). He initialization converges fastest because the variance is tuned to the layer width.

### Task 2 — Logistic Regression Classifier

Binary classification using sigmoid output and binary cross-entropy loss:

```
L = -(1/N) Σ [y·log(ŷ) + (1-y)·log(1-ŷ)]
```

Gradients derived fully by hand: `∇θ = (1/N) Xᵀ(ŷ - y)`.

## Results

### Task 1 — Regression (best config: lr=0.9, epochs=100, batch=32, He init)

Training curves show clean convergence. He initialization outperforms random and completely beats zero init:

![Task 1 Loss by Init Method — He](results/task1/loss_curves/loss_by_init_he.png)

![Task 1 Best Config Results](results/task1/loss_curves/best_config_results.png)

Effect of learning rate on convergence:

![Task 1 Loss at lr=0.9](results/task1/loss_curves/loss_by_lr_0.9.png)
![Task 1 Loss at lr=0.01](results/task1/loss_curves/loss_by_lr_0.01.png)

Full grid of train/val/test splits:

![Task 1 Train Val Test Grid](results/task1/loss_curves/train_val_test_grid.png)

### Task 2 — Classification (best config: lr=0.01, epochs=100, batch=16, He init)

![Task 2 Best Config](results/task2/loss_curves/best_config_results.png)

![Task 2 Normalized vs Unnormalized](results/task2/loss_curves/norm_vs_unnorm.png)

## What I Learned

The gradient for W2 is `a1ᵀ · δ_out`. The gradient for W1 requires the chain rule through sigmoid: `δ_hidden = (δ_out · W2ᵀ) ⊙ a1·(1-a1)`. Writing this out by hand and then verifying it against finite-difference numerical gradients is where backpropagation stops being a black box.

Normalization of inputs matters significantly — the `norm_vs_unnorm` plots show a direct comparison.

## How to Run

```bash
# Task 1 — Regression
python main.py --task 1

# Task 2 — Classification
python main.py --task 2

# Custom hyperparameters
python main.py --task 1 --lr 0.01 --epochs 150 --batch_size 64 --hidden_size 8
python main.py --task 2 --lr 0.9 --epochs 150 --batch_size 32

# Test different init methods
python main.py --task 1 --init_method zero
python main.py --task 1 --init_method random
python main.py --task 1 --init_method he
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--task` | required | `1` for regression, `2` for classification |
| `--lr` | 0.9 (T1) / 0.01 (T2) | Learning rate |
| `--epochs` | 100 | Training epochs |
| `--batch_size` | 32 (T1) / 16 (T2) | Mini-batch size |
| `--hidden_size` | 8 | Hidden neurons (Task 1 only) |
| `--init_method` | `he` | Weight init: `zero`, `random`, or `he` |
| `--seed` | 42 | Random seed |