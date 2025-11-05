import torch
import pytest
from src import IBPBasicMLPNetwork
from src import IBPReLU, IBPLinear, IBPSequential

@pytest.mark.parametrize("batch_size,inp_dim,num_classes", [(4, 8, 3), (2, 5, 2)])
def test_ibp_basic_mlp_shapes(batch_size, inp_dim, num_classes):
    '''Ensure output shape and basic properties are correct.'''
    torch.manual_seed(42)
    model = IBPBasicMLPNetwork(inp=inp_dim, out=num_classes)

    lower = torch.randn(batch_size, inp_dim)
    upper = lower + torch.abs(torch.randn_like(lower)) * 0.1  # ensure upper > lower
    true_labels = torch.randint(low=0, high=num_classes, size=(batch_size,))
    out = model(lower, upper, true_labels)

    assert out.shape == (batch_size, num_classes)
    assert torch.isfinite(out).all()

    # If bounds widen, upper bound should increase (monotonicity check)
    upper_wider = upper + 0.1
    out_wider = model(lower, upper_wider, true_labels)
    assert (out_wider >= out - 1e-6).all(), "Upper bound should increase with wider intervals"

@pytest.mark.parametrize("batch_size,inp_dim,num_classes", [(5, 5, 10), (3, 5, 5)])
def test_ibp_einsum(batch_size, inp_dim, num_classes):
    ''' Confirm functionality of einsum logic.'''
    torch.manual_seed(42)
    model = IBPBasicMLPNetwork(inp=inp_dim, out=num_classes)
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

    assert torch.allclose(out_eq, expected, atol=1e-5), "IBP elision mismatch when no uncertainty"

def test_ibp_elision_strict_tightness():
    '''
    Ensure elision of IBP on final layers yields strictly tighter upper bounds
    than naive propagation through the final linear layer.
    '''
    torch.manual_seed(0)
    B, inp_dim, hidden_dim, num_classes = 4, 32, 16, 10

    # full IBP model
    IBP_model = IBPSequential(IBPLinear(inp_dim, hidden_dim), IBPReLU(), IBPLinear(hidden_dim, num_classes))
    elision_model = IBPBasicMLPNetwork(inp=inp_dim, out=num_classes)

    # ensure both models have same weights
    elision_model.hidden_layers[0].layer.load_state_dict(IBP_model[0].layer.state_dict())
    elision_model.final_layer.load_state_dict(IBP_model[2].layer.state_dict())

    # Input intervals
    lower = torch.randn(B, inp_dim)
    upper = lower + torch.abs(torch.randn_like(lower)) * 0.3
    labels = torch.randint(0, num_classes, (B,))

    # naive full IBP
    _, upper_full = IBP_model(lower, upper)

    # elision version 
    elision_upper = elision_model(lower, upper, labels)

    # ensure tightness of elision version
    diff = upper_full - elision_upper
    mean_improvement = diff.mean().item()
    
    assert mean_improvement > 1e-4, (
        f"Expected elided bound to be *strictly* tighter, got mean diff={mean_improvement:.6f}"
    )

def test_ibp_basic_mlp_label_indexing():
    '''Ensure label indexing works correctly for multiple labels.'''
    torch.manual_seed(42)
    model = IBPBasicMLPNetwork(inp=4, out=3)

    lower = torch.zeros(2, 4)
    upper = torch.ones(2, 4)
    true_labels = torch.tensor([0, 2])

    out = model(lower, upper, true_labels)
    assert out.shape == (2, 3)
    # each sample's 'correct' class column is ~0 (W_true - W_true = 0)
    correct_cols = out[torch.arange(2), true_labels]
    assert torch.allclose(correct_cols, torch.zeros_like(correct_cols), atol=1e-5)

def test_large_batch():
    '''Stress test'''
    torch.manual_seed(42)
    model = IBPBasicMLPNetwork(inp=512, out=10)
    lower = torch.randn(64, 512)
    upper = lower + torch.abs(torch.randn_like(lower)) * 0.1
    labels = torch.randint(0, 10, (64,))
    out = model(lower, upper, labels)
    assert out.shape == (64, 10)

