# autograd

A small reverse-mode automatic differentiation engine, written from scratch in plain Python,
with a tiny neural-network library on top. Its gradients are tested three ways: each operation
against finite differences, a whole MLP against finite differences, and every gradient of the
MLP against PyTorch, where they agree to about `1e-15`.

## What's here

| File | What it does |
|------|--------------|
| [`value.py`](value.py) | `Value`, a scalar that records the operations applied to it and backpropagates gradients through the resulting graph. Supports `+`, `-`, `*`, `/`, `**` (constant exponent) and `tanh`, including the reflected forms like `2 * a` and `1 / a`. |
| [`nn.py`](nn.py) | `Neuron`, `Layer` and `MLP`, built only from `Value`. Each neuron computes `tanh(w · x + b)`. |
| [`train.py`](train.py) | Trains a 3 → 4 → 4 → 1 MLP on a four-example toy dataset with squared-error loss and plain gradient descent. Seeded, so every run gives the same result. |
| [`test_ops.py`](test_ops.py) | Checks the gradient of every operation, including reflected forms, negative and fractional powers, a value used twice, and a two-input product, against central differences. |
| [`test_mlp_grad.py`](test_mlp_grad.py) | Checks every parameter gradient of a 3 → 4 → 4 → 1 MLP against central differences, across 5 seeded networks, inputs and targets. |
| [`test_against_torch.py`](test_against_torch.py) | Copies the same MLP into PyTorch (float64), runs the same loss, and checks the loss, every weight and bias gradient, and the input gradient against PyTorch's. |
| [`derivations/`](derivations/) | Gradients worked out by hand before the engine existed, each checked numerically. |

### `derivations/`

- [`manual_scalar.py`](derivations/manual_scalar.py): a one-hidden-unit network
  (`y = w2 · tanh(w1·x + b1) + b2`) with hand-derived partial derivatives, compared with
  finite differences.
- [`manual_vector.py`](derivations/manual_vector.py): the same network in matrix form
  (`W1`, `b1`, `W2`, `b2`), using matrix-calculus backprop.
- [`gradcheck.py`](derivations/gradcheck.py): helpers used by `manual_vector.py`. `num_grad`
  gives a central-difference gradient for any NumPy array, and `rel_err` gives the maximum
  relative error.

## How it works

Each arithmetic operation on a `Value` returns a new `Value`. The new value remembers its
parents and holds a small `_backward` closure that applies the chain rule for that one
operation. Calling `loss.backward()`:

1. sorts the graph topologically with a depth-first search,
2. sets the output's gradient to `1.0`,
3. runs each node's `_backward` in reverse topological order.

Gradients are added with `+=`, not assigned. When a value is used more than once, the
contributions from every path therefore add up correctly. The same accumulation is why the
training loop resets `p.grad = 0.0` before each backward pass.

```python
from value import Value

a = Value(2.0)
b = Value(-3.0)
c = (a * b + a ** 2).tanh()
c.backward()
print(a.grad, b.grad)
```

## How it's verified

| Check | What it compares | Worst relative error (seeds 0–4) |
|---|---|---|
| `test_ops.py` | each operation vs. central differences | below the `1e-6` threshold |
| `test_mlp_grad.py` | every MLP parameter vs. central differences | `1.1e-9` to `2.1e-9` |
| `test_against_torch.py` | loss, every parameter and the input vs. PyTorch | `3.6e-16` to `2.1e-15` |

The two whole-network checks differ by about six orders of magnitude, and that is expected.
Central differences are an approximation, limited by truncation and rounding error at the
chosen step size. PyTorch is an independent exact implementation, so agreement there is
limited only by float64 rounding (machine epsilon is about `2.2e-16`).

**The tests can fail.** As a sanity check, I changed the power rule in `value.py` from
`n * x ** (n - 1)` to `n * x ** (n - 2)`. The MLP check jumped from about `1e-9` to `0.065`
and the test failed. It only caught the bug by a margin that depended on the seed, because the
MLP uses only `** 2` in its loss. This is why `test_ops.py` checks `**` directly with
exponents 3, −2 and 0.5.

**Training works.** With `random.seed(0)`, the toy network's loss falls from `1.795` to `0.0080`
in 100 steps, and its predictions are `0.9427, −0.9398, −0.9325, 0.9345` for targets
`1, −1, −1, 1`.

## Running it

Requires Python 3.10+. The engine itself has no dependencies. NumPy is used by the
`derivations/` scripts, pytest runs the tests, and PyTorch is used only as a reference in
`test_against_torch.py`.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt

pytest -v                                # all 15 gradient tests
python train.py                          # loss per step, then predictions vs. targets
python test_mlp_grad.py                  # per-seed error vs. finite differences
python test_against_torch.py             # per-seed error vs. PyTorch
python derivations/manual_scalar.py      # hand-derived scalar gradients vs. numerical
python derivations/manual_vector.py      # hand-derived matrix gradients vs. numerical
```

## Limitations

- Scalars only: every number is its own `Value`, so it is slow and meant for learning, not use.
- `backward()` uses a recursive depth-first search, which hits Python's recursion limit on very
  deep graphs.
- The training loss is a sum over examples, not a mean, so the effective learning rate grows
  with the dataset size.

## License

[MIT](LICENSE)
