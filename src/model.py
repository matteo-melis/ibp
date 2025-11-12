from abc import ABC
import torch
import torch.nn as nn
from . import layers

class IBPNetwork(nn.Module, ABC):
    '''Basic MLP network with IBP wrapped layers'''
    def __init__(self, hidden_layers: layers.IBPSequential, final_layer: nn.Linear) -> None:
        super().__init__()
        self.hidden_layers = hidden_layers
        self.final_layer = final_layer
    
    def forward(self, lower: torch.Tensor, upper: torch.tensor, true_labels: torch.Tensor) -> torch.Tensor:
        ''' 
        Implements the forward pass of entire network.
        Calls interal forward method for all IBP layers and directly calculates last layer output (elision).
        '''

        # get penultimate lower and upper bounds from output of hidden layers
        bounds = (lower, upper)
        lower_p, upper_p = self.hidden_layers(*bounds)

        # final layer elision logic (corresponds to Eq. 9 arXiv:1810.12715)
        W = self.final_layer.weight # [num_classes, hidden_dim]
        b = self.final_layer.bias   # [num_classes]

        # We create a pseudo weight matrix that corresponds to the logit difference between each class and the true class
        # then we apply standard IBP to this pseudo matrix. 
        # This allows us to avoid something of the form: bounds(linear_loss(IBP(linear))) and instead combine the loss and linear function
        # into a single linear function, so we have: IBP(linear), yielding tighter bounds.
        W_pseudo = W.unsqueeze(0) - W[true_labels].unsqueeze(1) # [batch_size, num_classes, hidden_dim] = [1, num_classes, hidden_dim] - [batch_size, 1, hidden_dim]
        b_pseudo = b.unsqueeze(0) - b[true_labels].unsqueeze(1) # [batch_size, num_classes] = [1, num_classes] - [batch_size, 1] = [batch_size, num_classes]
        
        # Maximize z * w + b s.t. lower <= z <= upper.
        c = (lower_p + upper_p) / 2.
        r = (upper_p - lower_p) / 2.

        # use einsum to handle the batch multiplication nicely
        c = torch.einsum("bch,bh->bc", W_pseudo, c) + b_pseudo
        r = torch.einsum("bch,bh->bc", torch.abs(W_pseudo), r)

        # This is the upper bound of the logit difference: max(logit_i - logit_true), [batch_size, num_classes]
        return c + r

    def forward_clean(self, x: torch.Tensor) -> torch.tensor:
        hidden_output = self.hidden_layers.forward_clean(x)
        return self.final_layer.forward(hidden_output)

    @torch.no_grad()
    def forward_naive_IBP(self, lower: torch.Tensor, upper: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        '''
        Avoids elision logic for final layer, applies standard IBP through entire network instead. 
        Useful for plotting final bounding box for visuals.
        '''
        lower, upper = self.hidden_layers(lower, upper)
        W, b = self.final_layer.weight, self.final_layer.bias

        # compute center and radius
        c_in = (upper + lower) / 2.
        r_in = (upper - lower) / 2.

        # propagate affine bounds
        c_out = nn.functional.linear(input=c_in, weight=W, bias=b)
        r_out = nn.functional.linear(input=r_in, weight=torch.abs(W), bias=None)

        return c_out - r_out, c_out + r_out

class IBPTinyMLP(IBPNetwork):
    '''Toy Model for sanity tests.'''
    def __init__(self, inp=32, out=10):
        super().__init__(
            hidden_layers = layers.IBPSequential(
                layers.IBPLinear(inp, 16),
                layers.IBPReLU()
            ), 
            final_layer = nn.Linear(16, out)
        )

class IBPSmallCNN(IBPNetwork):
    '''Small CNN from IBP paper (arXiv:1810.12715) with wrapped layers'''
    def __init__(self, inp_channels = 1, out=10) -> None:
        super().__init__(
            hidden_layers = layers.IBPSequential(
                layers.IBPConv2D(in_channels=inp_channels, out_channels=16, kernel_size=4, stride=2), # outshape = (28 - 4 + 0)/2 + 1 = 13 -> (16, 13, 13)
                layers.IBPReLU(),
                layers.IBPConv2D(in_channels=16, out_channels=32, kernel_size=4, stride=1), # outshape = (13 - 4)/1 + 1 = 10 -> (32, 10, 10)
                layers.IBPReLU(),
                layers.IBPFlatten(),
                layers.IBPLinear(inp=32*10*10, out=100),
                layers.IBPReLU()
            ),
            final_layer = nn.Linear(in_features=100, out_features=out)
        )
        
class IBPMedCNN(IBPNetwork):
    '''Medium CNN from IBP paper (arXiv:1810.12715) with wrapped layers'''
    def __init__(self, inp_channels = 1, out=10) -> None:
        super().__init__(
            hidden_layers = layers.IBPSequential(
                layers.IBPConv2D(in_channels=inp_channels, out_channels=32, kernel_size=3, stride=1), # outshape = (28 - 3 + 0)/1 + 1 = 26 -> (32, 26, 26)
                layers.IBPReLU(),
                layers.IBPConv2D(in_channels=32, out_channels=32, kernel_size=4, stride=2), # outshape = (26 - 4)/2 + 1 = 12 -> (32, 12, 12)
                layers.IBPReLU(),
                layers.IBPConv2D(in_channels=32, out_channels=64, kernel_size=3, stride=1), # outshape = (12 - 3)/1 + 1 = 10 -> (64, 10, 10)
                layers.IBPReLU(),
                layers.IBPConv2D(in_channels=64, out_channels=64, kernel_size=4, stride=2), # outshape = (10 - 4)/2 + 1 = 4 -> (64, 4, 4)
                layers.IBPReLU(),
                layers.IBPFlatten(),
                layers.IBPLinear(inp=64*4*4, out=512),
                layers.IBPReLU(),
                layers.IBPLinear(inp=512, out=512),
                layers.IBPReLU()
            ),
            final_layer = nn.Linear(in_features=512, out_features=out)
        )

class IBPLargeCNN(IBPNetwork):
    '''Large CNN from IBP paper (arXiv:1810.12715) with wrapped layers'''
    def __init__(self, inp_channels = 1, out=10) -> None:
        super().__init__(
            hidden_layers = layers.IBPSequential(
                layers.IBPConv2D(in_channels=inp_channels, out_channels=64, kernel_size=3, stride=1), # outshape = (28 - 3 + 0)/1 + 1 = 26 -> (64, 26, 26)
                layers.IBPReLU(),
                layers.IBPConv2D(in_channels=32, out_channels=32, kernel_size=3, stride=1), # outshape = (26 - 3)/1 + 1 = 24 -> (64, 24, 24)
                layers.IBPReLU(),
                layers.IBPConv2D(in_channels=32, out_channels=128, kernel_size=3, stride=2), # outshape = (24 - 3)/2 + 1 = floor[11.5] ? -> (128, 11, 11) # TODO: confirm the floor here
                layers.IBPReLU(),
                layers.IBPConv2D(in_channels=64, out_channels=128, kernel_size=3, stride=1), # outshape = (11 - 3)/1 + 1 = 9 -> (128, 9, 9)
                layers.IBPReLU(),
                layers.IBPConv2D(in_channels=64, out_channels=128, kernel_size=3, stride=1), # outshape = (9 - 3)/1 + 1 = 7 -> (128, 7, 7)
                layers.IBPReLU(),
                layers.IBPFlatten(),
                layers.IBPLinear(inp=128*7*7, out=512),
                layers.IBPReLU()
            ),
            final_layer = nn.Linear(in_features=512, out_features=out)
        )