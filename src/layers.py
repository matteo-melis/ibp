import torch
import torch.nn as nn
import torch.nn.functional as F

class IBPSequential(nn.Sequential):
    '''Wraps sequential module to support bounds during forward pass instead of single input tensor.'''
    def __init__(self, *args):
        super().__init__(*args)

    def forward(self, lower: torch.Tensor, upper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for module in self:
            lower, upper = module(lower, upper)
        return lower, upper

    def forward_clean(self, input: torch.Tensor) -> torch.Tensor:
        for module in self.modules:
            out = module.forward_clean(input)
        return out

class IBPLinear(nn.Module):
    '''Linear layer module wrapper that propogates upper and lower bounds instead of input tensor'''
    def __init__(self, inp, out):
        super().__init__()
        self.layer = nn.Linear(inp, out)

    def forward(self, lower: torch.Tensor, upper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        '''Corresponding implementation of Eq. 6 in IBP paper (arXiv:1810.12715)'''
        W = self.layer.weight

        # Use center and radius for efficiency on affine layers, page 4 of paper
        c_in = (upper + lower) / 2.
        r_in = (upper - lower) / 2.

        c_out = self.layer(c_in)
        # use stateless function here since we need absolute value of weights and no bias term
        r_out = F.linear(input=r_in, weight=torch.abs(W), bias=None)

        return c_out - r_out, c_out + r_out
    
    def forward_clean(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input)
    
class IBPReLU(nn.Module):
    '''ReLU activation layer module wrapper that propogate upper and lower bounds instead of input tensor.'''
    def __init__(self):
        super().__init__()

    def forward(self, lower: torch.Tensor, upper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        '''Corresponding implementation of Eq. 7 in IBP paper (arXiv:1810.12715)'''
        return F.relu(lower), F.relu(upper)

    def forward_clean(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input)
    