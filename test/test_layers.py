import torch
from src.layers import IBPLinear, IBPReLU, IBPFlatten

def test_ibp_linear_forward():
    batch, inp, out = 4, 8, 3
    x_lower = torch.rand(batch, inp)
    x_upper = x_lower + 0.1
    layer = IBPLinear(inp, out)
    l, u = layer(x_lower, x_upper)
    assert l.shape == (batch, out)
    assert u.shape == (batch, out)
    # forward_clean matches normal linear pass
    x = torch.rand(batch, inp)
    assert torch.allclose(layer.forward_clean(x), layer.layer(x))

def test_ibp_relu_forward():
    x_lower = torch.tensor([[-1.0, 0.5], [0.1, -0.2]])
    x_upper = torch.tensor([[0.0, 1.0], [0.5, 0.3]])
    relu = IBPReLU()
    l, u = relu(x_lower, x_upper)
    # Bounds are preserved
    assert torch.allclose(l, torch.tensor([[0.0, 0.5], [0.1, 0.0]]))
    assert torch.allclose(u, torch.tensor([[0.0, 1.0], [0.5, 0.3]]))
    # forward_clean matches nn.ReLU
    x = torch.tensor([[-1.0, 0.5]])
    assert torch.allclose(relu.forward_clean(x), torch.relu(x))

def test_ibp_flatten():
    x_lower = torch.rand(2, 3, 4, 4)
    x_upper = x_lower + 0.1
    flatten = IBPFlatten()
    l, u = flatten(x_lower, x_upper)
    assert l.shape == (2, 48)
    assert u.shape == (2, 48)
