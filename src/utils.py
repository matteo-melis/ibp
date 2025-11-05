
def build_linear_scheduler(current_step: int, warmup_steps: int, rampup_steps: int, target_eps: float, target_kappa: float = 0.5) -> tuple[float, float]:
    '''Basic linear scheduler to compute correct values of kappa and epsilon during rampup phase of training.'''
    kappa, eps = 1.0, 0.0
    if current_step <= warmup_steps:
        return kappa, eps
    
    if current_step <= warmup_steps + rampup_steps:
        ramp_slope = (current_step - warmup_steps) / rampup_steps
        eps = ramp_slope * target_eps
        kappa = 1.0 - ramp_slope * (1.0 - target_kappa)
        return kappa, eps
    
    return target_kappa, target_eps
