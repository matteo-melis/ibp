import math
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import random
from random import randint
from src import IBPNetwork, IBPSequential, IBPLinear, IBPReLU, train_simple_ibp

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.manual_seed(42)
random.seed(42)

def figure4_plot():
    '''
        Script to generate Figure 4 from original IBP paper (arXiv:1810.12715)
    ''' 
    batch_size = 13
    eps = 0.08

    # Generate a sample set of 13 points in R^2 all seperated by at least eps=0.08 under an l_inf setting
    X = _generate_samples_under_l_p_dist_constraints()

    # [5 pos class, 8 neg class]
    y = torch.zeros(size=torch.Size([batch_size]), dtype=torch.long).unsqueeze(1)
    y[0:4] = 1

    lower = (X - eps).clamp(0, 1)
    upper = (X + eps).clamp(0, 1)

    # Gowal et al. 2018 use a 2-100-100-100-2 fully connected MLP with ReLU activation
    model = IBPNetwork(
        hidden_layers=IBPSequential(IBPLinear(2, 100),IBPReLU(), IBPLinear(100, 100), IBPReLU(), IBPLinear(100, 100), IBPReLU()),
        final_layer=nn.Linear(100, 2)
    )
    
    # take a single point from positive class and compute IBP bounds
    point_idx = randint(0, 4) 
    with torch.no_grad():
        l_final, u_final = model.forward_naive_IBP(lower[point_idx], upper[point_idx])

    # Compute 'true polytope' by dense sampling around the input space
    n_samples = 25000
    perturbations = torch.empty(n_samples, 2).uniform_(-eps, eps) # random tensor of shape [25,000, 2] with values between [-0.8, 0.8]
    perturbed_space = (X[point_idx] + perturbations).clamp(0, 1)

    # forward clean to see where outputs map
    with torch.no_grad():
        polytope = model.forward_clean(perturbed_space)

    plt.figure(figsize=(5,5))
    # perturbed_space[:,0] (perturbed_space[:,1]) are the perturbed x-values (y-values resp.) from input [x, y] in R^2 
    plt.scatter(perturbed_space[:,0], perturbed_space[:,1], alpha=0.2, color='gray', label="Original perturbed space")
    # polytope[:,0] (polytope[:,1]) are the perturbed x-values (y-values resp.) from input [x, y] in R^2 after a forward pass through the network
    plt.scatter(polytope[:,0], polytope[:,1], alpha=0.2, color='red', label="Adversarial polytope")

    # Plot IBP bounds as a bounding box around the final polytope
    rect_lower = l_final.squeeze(0)
    rect_upper = u_final.squeeze(0)
    plt.plot([rect_lower[0], rect_upper[0], rect_upper[0], rect_lower[0], rect_lower[0]],
            [rect_lower[1], rect_lower[1], rect_upper[1], rect_upper[1], rect_lower[1]],
            color='green', linewidth=2, label="IBP bounds")
    plt.xlabel("$z_{K,1}$ (Class 0 logits)")
    plt.ylabel("$z_{K,2}$ (Class 1 logits)")
    plt.grid(True, linestyle=':', color='0.75')
    plt.title("IBP Bounds vs Adversarial Polytope: Training Step 0")
    plt.legend(loc='upper left')
    plt.savefig(os.path.join(ROOT_DIR, "figures", "Figure_4_trainstep_0.png"))

    # now train the model for 100 epochs, bounds should get tighter...
    model_trained = train_simple_ibp(model, X, y, train_eps=eps, target_kappa=0.5)
    with torch.no_grad():
        l_final, u_final = model_trained.forward_naive_IBP(lower[point_idx], upper[point_idx])
    with torch.no_grad():
        polytope = model_trained.forward_clean(perturbed_space)
    
    plt.figure(figsize=(5,5))
    # perturbed_space[:,0] (perturbed_space[:,1]) are the perturbed x-values (y-values resp.) from input [x, y] in R^2 
    plt.scatter(perturbed_space[:,0], perturbed_space[:,1], alpha=0.2, color='gray', label="Original perturbed space")
    # polytope[:,0] (polytope[:,1]) are the perturbed x-values (y-values resp.) from input [x, y] in R^2 after a forward pass through the network
    plt.scatter(polytope[:,0], polytope[:,1], alpha=0.2, color='red', label="Adversarial polytope")

    # Plot IBP bounds as a bounding box around the final polytope
    rect_lower = l_final.squeeze(0)
    rect_upper = u_final.squeeze(0)
    plt.plot([rect_lower[0], rect_upper[0], rect_upper[0], rect_lower[0], rect_lower[0]],
            [rect_lower[1], rect_lower[1], rect_upper[1], rect_upper[1], rect_lower[1]],
            color='green', linewidth=2, label="IBP bounds")
    plt.xlabel("$z_{K,1}$ (Class 0 logits)")
    plt.ylabel("$z_{K,2}$ (Class 1 logits)")
    plt.grid(True, linestyle=':', color='0.75')
    plt.title("IBP Bounds vs Adversarial Polytope: Training Step 100")
    plt.legend(loc='upper left')
    plt.savefig(os.path.join(ROOT_DIR, "figures", "Figure_4_trainstep_100.png"))

    # now train the model for 1000 epochs, bounds should get tighter...
    model_trained = train_simple_ibp(model, X, y, train_eps=eps, target_kappa=0.5, warmup_steps=100, rampup_steps=200, epochs=1000)
    with torch.no_grad():
        l_final, u_final = model_trained.forward_naive_IBP(lower[point_idx], upper[point_idx])
    with torch.no_grad():
        polytope = model_trained.forward_clean(perturbed_space)
    
    
    plt.figure(figsize=(5,5))
    # perturbed_space[:,0] (perturbed_space[:,1]) are the perturbed x-values (y-values resp.) from input [x, y] in R^2 
    plt.scatter(perturbed_space[:,0], perturbed_space[:,1], alpha=0.2, color='gray', label="Original perturbed space")
    # polytope[:,0] (polytope[:,1]) are the perturbed x-values (y-values resp.) from input [x, y] in R^2 after a forward pass through the network
    plt.scatter(polytope[:,0], polytope[:,1], alpha=0.2, color='red', label="Adversarial polytope")

    # Plot IBP bounds as a bounding box around the final polytope
    rect_lower = l_final.squeeze(0)
    rect_upper = u_final.squeeze(0)
    plt.plot([rect_lower[0], rect_upper[0], rect_upper[0], rect_lower[0], rect_lower[0]],
            [rect_lower[1], rect_lower[1], rect_upper[1], rect_upper[1], rect_lower[1]],
            color='green', linewidth=2, label="IBP bounds")
    plt.xlabel("$z_{K,1}$ (Class 0 logits)")
    plt.ylabel("$z_{K,2}$ (Class 1 logits)")
    plt.grid(True, linestyle=':', color='0.75')
    plt.title("IBP Bounds vs Adversarial Polytope: Training Step 1000")
    plt.legend(loc='upper right')
    plt.savefig(os.path.join(ROOT_DIR, "figures", "Figure_4_trainstep_1000.png"))

def _generate_samples_under_l_p_dist_constraints(num_samples=13, hidden_dim=1, input_dim=2, min_dist=0.08, lp_norm_setting=math.inf) -> torch.Tensor:
    '''
        Naive method to generate a tensor of points all spaced apart by a certain Lp norm metric distance.
    '''
    points_list = []
    max_attempts = 1000 * num_samples
    attempts = 0

    while len(points_list) < num_samples:
        if attempts > max_attempts:
            raise RuntimeError(f"Failed to find {num_samples} points with min_dist={min_dist}. "
                             f"Only found {len(points_list)}. Try a smaller min_dist.")
        
        # generate a new candidate point
        p_new = torch.rand(hidden_dim, input_dim)
        
        # check against all existing points
        is_valid = True
        for p_existing in points_list:
            # we need to squeeze our points (1, 2) -> (2,) for torch.linalg.norm to compute correct norm since it uses dim=1 for inf etc
            p_new_vec = p_new.squeeze()
            p_existing_vec = p_existing.squeeze()

            # Calculate L-p distance
            # e.g. L_inf(a, b) = max(|a_i - b_i|)
            dist = torch.linalg.norm(p_new_vec - p_existing_vec, ord=lp_norm_setting)
            if dist < min_dist:
                is_valid = False
                break 
        
        if is_valid:
            points_list.append(p_new)
    
        attempts += 1
    
    # stack all valid points into the final tensor
    # torch.stack creates a new dimension giving (13, 1, 2)
    return torch.stack(points_list)

if __name__ == "__main__":
    figure4_plot()
