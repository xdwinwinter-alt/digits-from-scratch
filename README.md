# digits-from-scratch

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-97.87%25-brightgreen)
![Parameters](https://img.shields.io/badge/parameters-101%2C770-informational)
![License](https://img.shields.io/badge/license-MIT-blue)
![CI](https://github.com/xdwinwinter-alt/digits-from-scratch/actions/workflows/verify.yml/badge.svg)

A two-layer neural network that reads handwritten digits, written from scratch in
NumPy — no PyTorch, no TensorFlow, no autograd. The trained weights are then
re-implemented in plain JavaScript so the model runs in the browser with no server.

**[Try the demo](https://xdwinwinter-alt.github.io/digits-from-scratch/)**

![Drawing a 7 in the browser demo and seeing the model's prediction](preview.jpg)

## Results

| | |
|---|---|
| Architecture | 784 → 128 (ReLU) → 10 (softmax) |
| Training data | MNIST, 60,000 images |
| Test accuracy | **97.87%** on 10,000 unseen images |
| Training time | ~25 seconds on a laptop CPU, 8 epochs |
| Parameters | 101,770 |

The browser port was checked against the Python model on the first 1,000 test
images and scores 98.00% — the two implementations agree.

## How it works

**Forward pass.** Each 28×28 image is flattened to 784 inputs. The hidden layer
computes `z1 = x·W1 + b1` and applies ReLU. The output layer computes
`z2 = a1·W2 + b2` and applies softmax to produce ten probabilities.

**Loss.** Mean cross-entropy over the batch.

**Backward pass.** The gradients are derived by hand rather than by a library:

```
dlogits = (softmax(z2) - one_hot(y)) / batch_size
dW2     = a1ᵀ · dlogits
db2     = sum(dlogits) over the batch
da1     = dlogits · W2ᵀ
dz1     = da1 * (z1 > 0)          # ReLU derivative
dW1     = xᵀ · dz1
db1     = sum(dz1) over the batch
```

**Optimiser.** Adam, implemented in `model.py` so the update rule is visible
instead of hidden behind a library call.

Weights are initialised with He scaling because ReLU layers otherwise lose
variance as depth grows.

## The browser demo

`docs/` contains a from-scratch JS version of the same network. It loads
`weights.json` (the exported weights, rounded to four decimals) and runs the
forward pass on the CPU, roughly 0.1 ms per prediction.

The interesting part is preprocessing. A drawing is averaged down to 28×28, then
transformed the way MNIST digits were: cropped to the ink, scaled so the longest
side is 20 pixels, and shifted so the centre of mass sits in the middle. Skipping
that step is the difference between a model that looks broken and one that works.

## Run it yourself

```bash
pip install -r requirements.txt
python train.py                 # trains, prints accuracy, writes docs/weights.json
python -m http.server -d docs   # then open http://localhost:8000
```

Useful flags: `--epochs`, `--batch-size`, `--lr`, `--hidden`, `--seed`.

MNIST is downloaded automatically into `data/` on first run and is gitignored.

## Files

| File | Purpose |
|---|---|
| `data.py` | Downloads and parses the raw MNIST IDX files |
| `model.py` | The network, the hand-written gradients, and Adam |
| `train.py` | Training loop, evaluation, weight export |
| `docs/` | The browser demo (HTML, CSS, JS, exported weights) |

## What I would try next

- A second hidden layer, to test whether depth buys anything at this scale
- Dropout and weight decay, to close the train/test gap (99.5% vs 97.9%)
- bfloat16 or int8 weights, to shrink the 2 MB `weights.json`
- Convolutions, which need far fewer parameters to exploit image structure

## A note on scope

This is a learning project. Its point is that every gradient is written by hand
and every number above is reproducible by running `python train.py`. A framework
would reach higher accuracy in fewer lines; the value here is understanding what
the framework is doing.
