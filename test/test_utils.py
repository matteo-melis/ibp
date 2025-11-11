import torch
from src.utils import build_linear_scheduler, data_loader_MNIST

def test_build_linear_scheduler_behavior():
    """Ensure scheduler produces expected kappa and eps values"""
    warmup_steps = 2_000
    rampup_steps = 10_000
    training_eps = 0.3
    target_kappa = 0.5

    # during warmup phase -> eps=0, kappa=1
    kappa, eps = build_linear_scheduler(500, warmup_steps, rampup_steps, training_eps, target_kappa)
    assert kappa == 1.0 and eps == 0.0

    # halfway through ramp up phase -> eps ~= 0.15, kappa ~= 0.75
    step_mid = warmup_steps + rampup_steps // 2
    kappa_mid, eps_mid = build_linear_scheduler(step_mid, warmup_steps, rampup_steps, training_eps, target_kappa)
    assert 0.15 - 1e-2 < eps_mid < 0.15 + 1e-2, "Epsilon should be ~= 0.15 at halfway point"
    assert 0.75 - 1e-2 < kappa_mid < 0.75 + 1e-2, "Kappa should be ~= 0.75 at halfway point"

    # output ~= target values
    step_final = warmup_steps + rampup_steps
    kappa_final, eps_final = build_linear_scheduler(step_final, warmup_steps, rampup_steps, training_eps, target_kappa)
    assert abs(kappa_final - target_kappa) < 1e-6
    assert abs(eps_final - training_eps) < 1e-6


def test_data_loader_mnist_shapes_and_range():
    """Smoke test for MNIST data loader"""
    train_loader, test_loader = data_loader_MNIST()

    x_batch, y_batch = next(iter(train_loader))
    assert x_batch.ndim == 4, f"Expected [B,1,28,28], got {x_batch.shape}"
    assert x_batch.shape[1:] == (1, 28, 28)
    assert y_batch.ndim == 1
    assert (x_batch >= 0).all() and (x_batch <= 1).all(), "MNIST tensors should be normalized to [0,1]"

    # check one batch from test loader too
    x_test, y_test = next(iter(test_loader))
    assert x_test.shape[1:] == (1, 28, 28)
    assert y_test.ndim == 1
    assert (x_test >= 0).all() and (x_test <= 1).all(), "MNIST tensors should be normalized to [0,1]"
