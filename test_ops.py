# test_ops.py
from value import Value

def check(f, x0, eps=1e-6, tol=1e-6):
    """Backprop gradient of f at x0 vs central difference."""
    a = Value(x0)
    f(a).backward()
    num = (f(Value(x0 + eps)).data - f(Value(x0 - eps)).data) / (2 * eps)
    assert abs(a.grad - num) / max(abs(a.grad), abs(num), 1e-12) < tol

def test_add():
    check(lambda a: a + 3.0, 1.7)

def test_radd():
    check(lambda a: 3.0 + a, 1.7)

def test_mul():
    check(lambda a: a * 2.5, 1.7)

def test_rmul():
    check(lambda a: 2.5 * a, 1.7)

def test_sub():
    check(lambda a: a - 3.0, 1.7)

def test_rsub():
    check(lambda a: 3.0 - a, 1.7)

def test_neg():
    check(lambda a: -a, 1.7)

def test_div():
    check(lambda a: a / 2.0, 1.7)

def test_rdiv():
    check(lambda a: 2.0 / a, 1.7)

def test_pow():
    check(lambda a: a**3 , 1.7)
    check(lambda a: a**-2, 1.7)
    check(lambda a: a**0.5, 1.7)

def test_tanh():
    check(lambda a: a.tanh(), 3.0)
    check(lambda a: a.tanh(), 0.3)

def test_reuse():
    check(lambda a: a* a + a, 1.7)

def check2(f, x0, y0, eps=1e-6, tol=1e-6):
    """Backprop gradients of f(a, b) w.r.t. both a and b vs central differences."""
    a, b = Value(x0), Value(y0)
    f(a, b).backward()

    num_a = (f(Value(x0 + eps), Value(y0)).data - f(Value(x0 - eps), Value(y0)).data) / (2 * eps)
    num_b = (f(Value(x0), Value(y0 + eps)).data - f(Value(x0), Value(y0 - eps)).data) / (2 * eps)

    for ana, num in [(a.grad, num_a), (b.grad, num_b)]:
        assert abs(ana - num) / max(abs(ana), abs(num), 1e-12) < tol

def test_two_inputs():
    check2(lambda a, b: a*b , 1.7, -0.6)