import torch
import torch.nn as nn
from src import IBPBasicMLPNetwork

class IBPLoss(nn.Module):
    '''
    Defines the regularised training objective (Eq. 12) of arXiv:1810.12715:
        L_reg = kappa * C.E-Loss(logits, y_true) + (1-kappa) * C.E-Loss(upperbound_logits, y_true)
    '''
    def __init__(self, eps: float, kappa: float):
        super().__init__()
        self.eps = eps
        self.kappa = kappa
    
    def forward(self, model: IBPBasicMLPNetwork, x: torch.Tensor, true_labels: torch.Tensor):
        # kappa * C.E-Loss(logits, y_true)
        logits = model.forward_clean(x)
        l_fit = self.kappa * nn.CrossEntropyLoss(logits, true_labels)

        if self.eps > 0:
            # (1-kappa) * C.E-Loss(upperbound_logits, y_true)
            lower, upper = x - self.eps, x + self.eps
            logit_upper = model(lower, upper, true_labels)
            l_rob = (1 - self.kappa) * nn.CrossEntropyLoss(logit_upper, true_labels)
            return l_fit + l_rob
        
        return l_fit



