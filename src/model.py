import torch
import torch.nn as nn
from . import layers

class IBPBasicMLPNetwork(nn.Module):
    '''Basic MLP network with IBP wrapped layers'''
    def __init__(self, inp = 32, out=2) -> None:
        super().__init__()
        self.hidden_layers = layers.IBPSequential(
            layers.IBPLinear(inp, 16),
            layers.IBPReLU()
        )
        self.final_layer = nn.Linear(16, out)
    
    @torch.no_grad()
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

        # This is the upper bound of the logit difference: max(logit_i - logit_true)
        return c + r

    @torch.no_grad()
    def forward_clean(self, x: torch.Tensor) -> torch.tensor:
        hidden_output = self.hidden_layers.forward_clean(x)
        return self.final_layer.forward(hidden_output)
