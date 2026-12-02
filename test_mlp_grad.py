import random

from value import Value
from nn import MLP


def make_loss(net, x, t):
    output = net(x)
    return 0.5 * (output - t) ** 2


def max_rel_grad_error(seed, eps=1e-5):
    """Worst relative error between backprop and central-difference gradients
    over every MLP parameter, for one seeded network, input and target."""
    random.seed(seed)
    net = MLP(3, [4, 4, 1])
    x = [Value(random.uniform(-2, 2)) for _ in range(3)]
    t = random.uniform(-1, 1)

    loss = make_loss(net, x, t)
    loss.backward()
    analytic = [p.grad for p in net.parameters()]

    worst = 0.0
    for i, p in enumerate(net.parameters()):
        old = p.data
        p.data = old + eps; up = make_loss(net, x, t).data
        p.data = old - eps; down = make_loss(net, x, t).data
        p.data = old
        num = (up - down) / (2 * eps)
        ana = analytic[i]
        rel = abs(ana - num) / max(abs(ana), abs(num), 1e-12)
        worst = max(worst, rel)
    return worst


def test_mlp_grad():
    for seed in range(5):
        assert max_rel_grad_error(seed) < 1e-6, f"seed {seed}"


if __name__ == "__main__":
    for seed in range(5):
        print(seed, max_rel_grad_error(seed))
