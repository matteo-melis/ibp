import torch
import torch.nn as nn
from . import IBPNetwork

class IBPLoss(nn.Module):
    '''
    Defines the regularised training objective (Eq. 12) of arXiv:1810.12715:
        L_reg = kappa * C.E-Loss(logits, y_true) + (1-kappa) * C.E-Loss(upperbound_logits, y_true)
    '''
    def __init__(self, loss: callable = nn.CrossEntropyLoss()):
        super().__init__()
        self.loss = loss
    
    def forward(self, model: IBPNetwork, x: torch.Tensor, true_labels: torch.Tensor, eps: float, kappa: float):
        # kappa * C.E-Loss(logits, y_true)
        logits = model.forward_clean(x)
        l_fit = kappa * self.loss(logits, true_labels)
        
        if eps == 0:
            return l_fit

        lower = (x - eps).clamp(0, 1)
        upper = (x + eps).clamp(0, 1)

        # compute upper bound on the logit difference through an IBP forward pass
        logit_upper = model(lower, upper, true_labels)

        # (1-kappa) * C.E-Loss(upperbound_logits, y_true)
        l_rob = (1.0 - kappa) * self.loss(logit_upper, true_labels)

        # L_reg = kappa * C.E-Loss(logits, y_true) + (1-kappa) * C.E-Loss(upperbound_logits, y_true)
        return l_fit + l_rob