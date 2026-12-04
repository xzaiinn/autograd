"""Compare every gradient from our engine with PyTorch's on an identical network.

Finite differences check the engine against an approximation of itself. PyTorch is an
independent implementation, so agreement here is a stronger check.
"""

import random

import torch

from value import Value
from nn import MLP


def rel_diff(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def max_rel_diff_vs_torch(seed):
    random.seed(seed)
    net = MLP(3, [4, 4, 1])
    x_vals = [random.uniform(-2, 2) for _ in range(3)]
    t = random.uniform(-1, 1)

    # --- our engine ---
    x = [Value(v) for v in x_vals]
    loss = 0.5 * (net(x) - t) ** 2
    loss.backward()

    # --- PyTorch copy: one (W, b) per layer, row j of W = neuron j's weights ---
    layers = []
    for layer in net.layers:
        W = torch.tensor([[w.data for w in n.w] for n in layer.neurons],
                         dtype=torch.float64, requires_grad=True)
        b = torch.tensor([n.b.data for n in layer.neurons],
                         dtype=torch.float64, requires_grad=True)
        layers.append((W, b))

    # --- same forward pass and loss in PyTorch ---
    h = torch.tensor(x_vals, dtype=torch.float64, requires_grad=True)
    x_t = h  # keep a handle on the input to compare its gradient too
    for W, b in layers:
        h = torch.tanh(W @ h + b)
    loss_t = 0.5 * (h[0] - t) ** 2
    loss_t.backward()

    # --- compare: loss, every weight and bias, and the input ---
    worst = rel_diff(loss.data, loss_t.item())
    for layer, (W, b) in zip(net.layers, layers):
        for j, neuron in enumerate(layer.neurons):
            for i, w in enumerate(neuron.w):
                worst = max(worst, rel_diff(w.grad, W.grad[j, i].item()))
            worst = max(worst, rel_diff(neuron.b.grad, b.grad[j].item()))
    for i, xi in enumerate(x):
        worst = max(worst, rel_diff(xi.grad, x_t.grad[i].item()))
    return worst


def test_against_torch():
    for seed in range(5):
        assert max_rel_diff_vs_torch(seed) < 1e-10, f"seed {seed}"


if __name__ == "__main__":
    for seed in range(5):
        print(seed, max_rel_diff_vs_torch(seed))
