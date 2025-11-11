import torch
import pytest
from src import IBPTinyMLP, IBPSmallCNN, IBPReLU, IBPLinear, IBPSequential, data_loader_MNIST

@pytest.mark.parametrize("batch_size,inp_dim,num_classes", [(4, 8, 3), (2, 5, 2)])
def test_ibp_basic_mlp_shapes(batch_size, inp_dim, num_classes):
    '''Ensure output shape and basic properties are correct.'''
    torch.manual_seed(42)
    model = IBPTinyMLP(inp=inp_dim, out=num_classes)

    lower = torch.randn(batch_size, inp_dim)
    upper = lower + torch.abs(torch.randn_like(lower)) * 0.1  # ensure upper > lower
    true_labels = torch.randint(low=0, high=num_classes, size=(batch_size,))
    out = model(lower, upper, true_labels)

    assert out.shape == (batch_size, num_classes)
    assert torch.isfinite(out).all()

    # If initial bounds widen, upper bound should increase (monotonicity check)
    upper_wider = upper + 0.1
    out_wider = model(lower, upper_wider, true_labels)
    assert (out_wider >= out).all(), "Upper bound should increase with wider intervals"

@pytest.mark.parametrize("batch_size,inp_dim,num_classes", [(5, 5, 10), (3, 5, 5)])
def test_ibp_einsum(batch_size, inp_dim, num_classes):
    ''' Confirm functionality of einsum logic.'''
    torch.manual_seed(42)
    model = IBPTinyMLP(inp=inp_dim, out=num_classes)
    true_labels = torch.randint(low=0, high=num_classes, size=(batch_size,))

    # When lower == upper, IBP reduces to exact linear evaluation (no uncertainty)
    lower_eq = torch.randn(batch_size, inp_dim)
    upper_eq = lower_eq.clone()
    out_eq = model(lower_eq, upper_eq, true_labels)

    # compute manually: (W_y - W_ytrue) * x + (b_y - b_ytrue)
    W = model.final_layer.weight  # [C, H]
    b = model.final_layer.bias    # [C]
    x = model.hidden_layers(lower_eq, upper_eq)[0]  # no uncertainty -> hidden layer output is deterministic

    expected = torch.empty_like(out_eq)
    for i in range(batch_size):
        W_diff = W - W[true_labels[i]]
        b_diff = b - b[true_labels[i]]
        expected[i] = x[i] @ W_diff.T + b_diff

    assert torch.allclose(out_eq, expected), "IBP elision mismatch when no uncertainty"

def test_ibp_elision_strict_tightness():
    '''
    Ensure elision of IBP on final layers yields strictly tighter upper bounds
    than naive propagation through the final linear layer.
    '''
    torch.manual_seed(42)
    inp_dim, hidden_dim, num_classes = 32, 16, 10

    # full IBP model
    IBP_model = IBPSequential(IBPLinear(inp_dim, hidden_dim), IBPReLU(), IBPLinear(hidden_dim, num_classes))
    elision_model = IBPTinyMLP(inp=inp_dim, out=num_classes)

    # ensure both models have same weights
    elision_model.hidden_layers[0].layer.load_state_dict(IBP_model[0].layer.state_dict())
    elision_model.final_layer.load_state_dict(IBP_model[2].layer.state_dict())

    x = torch.rand(size=torch.Size([hidden_dim, inp_dim]))
    labels = torch.randint(low=0, high=num_classes, size=torch.Size([1]))
    eps = 0.3
    lower, upper = x - eps, x + eps

    # naive full IBP
    lower_full, upper_full = IBP_model(lower, upper) # this is the upper bound on the raw logits z_i, we need upper bound on logit difference
    # we need to compute the upper bound of (z_i - z_true) this is essentially max(z_i - z_true) = max(z_i) - min(z_true)
    # so we need to find lower bound of z_true
    true_labels_lower_bound = lower_full[labels].unsqueeze(1)
    naive_upper = upper_full - true_labels_lower_bound

    # elision version 
    elision_upper = elision_model(lower, upper, labels)

    # ensure tightness of elision version
    diff = naive_upper - elision_upper
    mean_improvement = diff.mean().item()

    assert mean_improvement > 0.1, (
        f"Expected elided bound to be strictly tighter, got mean diff={mean_improvement:.6f}"
    )

def test_ibp_basic_mlp_label_indexing():
    '''Ensure label indexing works correctly for multiple labels.'''
    torch.manual_seed(42)
    model = IBPTinyMLP(inp=4, out=3)

    lower = torch.zeros(2, 4)
    upper = torch.ones(2, 4)
    true_labels = torch.tensor([0, 2])

    out = model(lower, upper, true_labels)
    assert out.shape == (2, 3)
    # each samples 'correct' class column should be ~0 (W_true - W_true = 0)
    correct_cols = out[torch.arange(2), true_labels]
    assert torch.allclose(correct_cols, torch.zeros_like(correct_cols))

def test_cnn_mnist_forward():
    '''Smoke test for CNN forward pass on MNIST'''
    torch.manual_seed(42)
    train_loader, _ = data_loader_MNIST()
    model = IBPSmallCNN()
    eps = 0.1

    for data, labels in train_loader:
        model.forward_clean(data)
        model.forward(lower = data - eps, upper= data + eps, true_labels = labels)
