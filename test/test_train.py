import torch
import pytest
from types import SimpleNamespace
from src import train, IBPSmallCNN, IBPLoss, data_loader_MNIST, train_mnist

def test_scheduler_step_progression():
    """Ensure LR decays correctly per-batch at milestone steps"""
    torch.manual_seed(42)
    model = IBPSmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[2, 4], gamma=0.1
    )

    lrs = []
    for _ in range(6):
        lrs.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()

    assert lrs[0] == 1e-3
    # after step 2 lr should drop to 1e-4
    assert lrs[2] < lrs[1]
    assert lrs[2] == 1e-4
    # step 4 lr should drop again
    assert lrs[4] < lrs[3]
    assert lrs[4] == 1e-5

@pytest.mark.slow #TODO: register marker properly in a pyproject.toml
def test_loss_decreases():
    """Run a few batches and verify the loss generally decreases."""
    torch.manual_seed(42)
    args = SimpleNamespace(
        adam_lr = 1e-3,
        adam_decay = 0.1,
        lr_decay_steps=[],
        epochs=1,
        warmup_steps=0,
        rampup_steps=0,
        training_eps=0.15,
        target_kappa=0.5,
        target_eps=0.1,
    )

    model = IBPSmallCNN()
    loss_fn = IBPLoss()
    train_data, _ = data_loader_MNIST()

    # take single batch of inputs
    train_batch = next(iter(train_data))
    assert train_batch[0].shape == torch.Size([100, 1, 28, 28])
    assert train_batch[1].shape == torch.Size([100])

    # Compute initial standard and robust loss on first batch
    initial_std_loss = loss_fn(model, train_batch[0], train_batch[1], eps=0, kappa=1).item()
    initial_rob_loss = loss_fn(model, train_batch[0], train_batch[1], eps=args.target_eps, kappa=args.target_kappa).item()

    # train model for 1 epoch
    trained_model = train_mnist(model, args, verbose=False)

    # Compute final loss on same batch
    final_std_loss = loss_fn(trained_model, train_batch[0], train_batch[1], eps=0, kappa=1).item()
    final_rob_loss = loss_fn(trained_model, train_batch[0], train_batch[1], eps=args.target_eps, kappa=args.target_kappa).item()

    assert final_std_loss < initial_std_loss, f"Training did not decrease the standard loss on the first batch, got initial: {initial_std_loss:.4f}, final: {final_std_loss:.4f}"
    assert final_rob_loss < initial_rob_loss, f"Training did not decrease the robust loss on the first batch, got initial: {initial_rob_loss:.4f}, final: {final_rob_loss:.4f}"


def test_test_mnist_output(monkeypatch):
    """Ensure test_mnist runs end-to-end and returns scalar error rates."""
    torch.manual_seed(42)
    model = IBPSmallCNN()

    # monkey patch fake test set
    dummy_data = torch.rand(4, 1, 28, 28)
    dummy_labels = torch.randint(0, 10, (4,))
    test_loader = [(dummy_data, dummy_labels)]
    monkeypatch.setattr(train, "MNIST_TEST_DATALOADER", test_loader)

    std_err, ver_err = train.test_mnist(model, target_eps=0.1)
    assert 0 <= std_err <= 1
    assert 0 <= ver_err <= 1
    assert torch.isfinite(torch.tensor([std_err, ver_err])).all()
