from abc import ABC, abstractmethod
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union
class IBPSequential(nn.Sequential):
    '''Wraps sequential module to support bounds during forward pass instead of single input tensor.'''
    def __init__(self, *args):
        super().__init__(*args)

    def forward(self, lower: torch.Tensor, upper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for module in self:
            lower, upper = module(lower, upper)
        return lower, upper

    def forward_clean(self, x: torch.Tensor) -> torch.Tensor:
        for module in self:
            x = module.forward_clean(x)
        return x
    
class IBPAffine(nn.Module, ABC):
    '''Corresponding implementation of Eq. 6 in IBP paper (arXiv:1810.12715)'''
    def __init__(self, layer: nn.Module, affine_fn: callable):
        super().__init__()
        self.layer = layer
        self.fn = affine_fn
    
    @abstractmethod
    def fn_kwargs(self):
        """Return kwargs for F.conv2d"""
        pass
    
    def forward(self, lower: torch.Tensor, upper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        W, b = self.layer.weight, self.layer.bias
        # Use center and radius for efficiency on affine layers, page 4 of paper
        c_in = (upper + lower) / 2.
        r_in = (upper - lower) / 2.

        c_out = self.fn(input=c_in, weight=W, bias=b, **self.fn_kwargs())
        r_out = self.fn(input=r_in, weight=torch.abs(W), bias=None, **self.fn_kwargs())

        return c_out - r_out, c_out + r_out

    def forward_clean(self, input: torch.Tensor) -> torch.Tensor:
        return self.layer(input)

class IBPLinear(IBPAffine):
    '''IBP wrapper for nn.Linear that supports upper and lower bounds instead of single tensor.'''
    def __init__(self, inp, out):
        super().__init__(layer=nn.Linear(inp, out), affine_fn=F.linear)
    
    def fn_kwargs(self):
        return {}

class IBPConv2D(IBPAffine):
    '''IBP wrapper for nn.Conv2d that supports upper and lower bounds instead of single tensor.'''
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0):
        super().__init__(
            layer=nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding), 
            affine_fn=F.conv2d
        )
    
    def fn_kwargs(self):
        return {"stride": self.layer.stride, "padding": self.layer.padding}
    
class IBPMonotonic(nn.Module):
    '''
        IBP wrapper for monotonic functions that preserve bounds (e.g. ReLU, Flatten etc.).
        Corresponding implementation of Eq. 7 in IBP paper (arXiv:1810.12715)
    '''
    def __init__(self, monotonic_fn: Union[callable, nn.Module]):
        super().__init__()
        self.fn = monotonic_fn

    def forward(self, lower: torch.Tensor, upper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.fn(lower), self.fn(upper)

    def forward_clean(self, input: torch.Tensor) -> torch.Tensor:
        return self.fn(input)
    
class IBPReLU(IBPMonotonic):
    def __init__(self):
        super().__init__(monotonic_fn=F.relu)

class IBPFlatten(IBPMonotonic):
    def __init__(self):
        super().__init__(monotonic_fn=nn.Flatten)

