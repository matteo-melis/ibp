import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from .model import IBPNetwork
from .attack import pgd_attack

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

class ExpressiveLoss(nn.Module):
    '''
    Defines an 'expressive' regularised training objective (MTL-IBP) based on Palma et. al 2024 arXiv:2305.13991
        L_MTL = kappa * L_adversarial + (1-kappa) * L_verified
    '''
    def __init__(self, loss: callable = nn.CrossEntropyLoss(), pgd_steps: int = 1):
        super().__init__()
        self.loss = loss
        self.pgd_steps = pgd_steps
    
    def forward(self, model: IBPNetwork, x: torch.Tensor, true_labels: torch.Tensor, eps: float, kappa: float):
        # for warmup phase we just use standard cross entropy
        if eps == 0:
            logits = model.forward_clean(x.detach().clone())
            return kappa * self.loss(logits, true_labels)

        # perform pgd to get x_adv
        lower = (x - eps).clamp(0, 1)
        upper = (x + eps).clamp(0, 1)
        loss = lambda logits: F.cross_entropy(logits, true_labels, reduction='none')
        # Palma et. al 2023 use a large step size and 1 step to ensure the attack is at the edge of the perturbation radius
        num_steps = 1
        step_size = 10 * eps # this is giving meh results as opposed to doing more steps and standard step size like 0.1
        x_adv = pgd_attack(copy.deepcopy(model), lower, upper, loss, num_steps, step_size)

        # kappa * L(logits_{x_adv}, y_true)
        logits_adv = model.forward_clean(x_adv.detach())
        l_adv = kappa * self.loss(logits_adv, true_labels)

        # compute upper bound on the logit difference through an IBP forward pass
        logit_upper = model(lower, upper, true_labels)

        # (1-kappa) * C.E-Loss(upperbound_logits, y_true)
        l_rob = (1.0 - kappa) * self.loss(logit_upper, true_labels)

        # L_reg = kappa * C.E-Loss(logits, y_true) + (1-kappa) * C.E-Loss(upperbound_logits, y_true)
        return l_adv + l_rob