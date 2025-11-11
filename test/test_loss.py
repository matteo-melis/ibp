import torch
import pytest
from src import IBPLoss, IBPSmallCNN

@pytest.mark.parametrize("batch_size", [1, 10, 100])
def test_ibp_loss(batch_size):
    '''
    Sanity check of custom loss behaviour.
    Loss should INCREASE as we increase eps (or lower kappa resp.) 
    '''
    torch.manual_seed(42)
    model = IBPSmallCNN()
    loss_fn = IBPLoss()
    x = torch.rand(size=torch.Size([batch_size, 1, 28, 28]))
    labels = torch.randint(low=0, high=10, size=torch.Size([batch_size]))

    e_k_schedule = [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)]
    losses = []
    for eps, kappa in e_k_schedule:
        loss = loss_fn(model, x, labels, eps=eps, kappa=kappa)
        assert loss.ndim == 0, "loss should be a scalar"
        assert torch.isfinite(loss), "loss must be finite"
        losses.append(loss.item())

    assert losses[0] < losses[1], "Loss should be lower when kappa=1 (standard CE only) vs kappa=0.5"
    assert losses[1] < losses[2], "Loss should increase when robust term is used (kappa=0)"
