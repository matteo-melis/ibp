import math
import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import random
from random import randint
from src import IBPNetwork, IBPSequential, IBPLinear, IBPReLU, train_simple_ibp, train_standard
from src.train import train_standard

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
    y[0:5] = 1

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
    plt.savefig(os.path.join(ROOT_DIR, "figures", "Figure_4_trainstep_100.png"))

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

    # now train the model for 800 epochs, bounds should get tighter...
    model_trained = train_simple_ibp(model, X, y, train_eps=eps, target_kappa=0.5, warmup_steps=100, rampup_steps=200, epochs=800)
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
    plt.title("IBP Bounds vs Adversarial Polytope: Training Step 800")
    plt.legend(loc='upper right')
    plt.savefig(os.path.join(ROOT_DIR, "figures", "Figure_4_trainstep_800.png"))

    plot_decision_boundaries()

def plot_decision_boundaries():
    '''
    Plots the decision boundaries of standard trained and IBP trained models.
    Inspired from Figure 3 of 'Provable Defenses via the Convex Outer Adversarial Polytope' (Wong et. al 2018, arXiv: 1711.00851)
    '''
    X = _generate_samples_under_l_p_dist_constraints(num_samples=12)
    y = torch.zeros(size=torch.Size([12]), dtype=torch.long).unsqueeze(1)
    y[0:5] = 1

    # create a dense grid of points to pass through network later to get decision boundary
    xs = torch.linspace(0, 1, 1000)
    ys = torch.linspace(0, 1, 1000)
    x_grid, y_grid = torch.meshgrid(xs, ys, indexing='xy')
    grid_points = torch.stack([x_grid.flatten(), y_grid.flatten()], dim=1)

    # train a standard and IBP model for 1000 epochs
    model_std = nn.Sequential(nn.Linear(2, 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU(), nn.Linear(100, 100), nn.ReLU())
    model_std = train_standard(model_std, X, y, epochs=1000)
    model_ibp = IBPNetwork(
        hidden_layers=IBPSequential(IBPLinear(2, 100),IBPReLU(), IBPLinear(100, 100), IBPReLU(), IBPLinear(100, 100), IBPReLU()),
        final_layer=nn.Linear(100, 2)
    ) 
    model_ibp = train_simple_ibp(model_ibp, X, y, train_eps=0.08, target_kappa=0.5, warmup_steps=100, rampup_steps=200, epochs=1000)

    # get predictions for our input space
    with torch.no_grad():
        ibp_grid_logits = model_ibp.forward_clean(grid_points)
        std_grid_logits = model_std.forward(grid_points)
    
    pred_grid_std = torch.argmax(std_grid_logits, dim=1).reshape(1000, 1000)
    pred_grid_ibp = torch.argmax(ibp_grid_logits, dim=1).reshape(1000, 1000)

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    for ax, preds, title in zip(
        axs,
        [pred_grid_std, pred_grid_ibp],
        ["Standard training", "IBP robust training"]
    ):
        # plot decision boundaries
        ax.contourf(x_grid, y_grid, preds, levels=1, cmap="coolwarm", alpha=0.5)

        # plot training samples
        colors = ["red" if label == 1 else "blue" for label in y]
        ax.scatter(X[:, :, 0], X[:, :, 1], c=colors, edgecolor="k", s=60)

        # plot L_inf boxes around each input 
        eps = 0.08
        for (x0, x1) in X[:, 0, :]:
            rect = plt.Rectangle(
                (x0 - eps, x1 - eps),
                2 * eps,
                2 * eps,
                linewidth=1.0,
                edgecolor="black",
                facecolor="none"
            )
            ax.add_patch(rect)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig(os.path.join(ROOT_DIR, "figures", "decision_boundary.png"))

def _generate_samples_under_l_p_dist_constraints(num_samples=13, hidden_dim=1, input_dim=2, min_dist=0.08, lp_norm_setting=math.inf) -> torch.Tensor:
    '''
        Naive method to generate a tensor of points all spaced apart by a certain Lp norm metric distance.
    '''
    min_dist = 2 * min_dist # length of bounding boxes sides are 2 * epsilon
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
