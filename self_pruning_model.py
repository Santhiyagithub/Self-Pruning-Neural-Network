"""
Self-Pruning Neural Network on CIFAR-10
========================================
Tredence AI Engineering Internship – Case Study Solution

Author : Santhiya
Task   : Build a feed-forward network that learns to prune itself during training
         via learnable sigmoid gates + L1 sparsity regularisation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import torchvision
import torchvision.transforms as transforms

import matplotlib
matplotlib.use("Agg")           # headless – no display needed
import matplotlib.pyplot as plt
import numpy as np
import os, time


# ─────────────────────────────────────────────
# PART 1 – PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that multiplies each weight by a
    learnable sigmoid gate.  Gates near 0 effectively prune connections.

    Forward pass:
        gates        = sigmoid(gate_scores)          ∈ (0, 1)
        pruned_weights = weight ⊙ gates              (element-wise)
        output       = input @ pruned_weights.T + bias
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard learnable weight & bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # Learnable gate scores – same shape as weight.
        # Initialised small so gates start near sigmoid(0) ≈ 0.5.
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming init for weight (good default for ReLU networks)
        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gate values in (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Element-wise: zero gate → zero contribution from that weight
        pruned_weights = self.weight * gates

        # Standard affine transform – gradients flow through both weight and gate_scores
        return F.linear(x, pruned_weights, self.bias)

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of gate values for this layer (always positive → no abs needed)."""
        return torch.sigmoid(self.gate_scores).sum()

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """Fraction of weights whose gate is below threshold."""
        gates = torch.sigmoid(self.gate_scores).detach()
        return (gates < threshold).float().mean().item()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ─────────────────────────────────────────────
# PART 2 – Network Definition
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feed-forward network for CIFAR-10 (32×32×3 = 3072 inputs, 10 classes).
    All linear layers are PrunableLinear so the network can prune itself.
    """

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = PrunableLinear(3 * 32 * 32, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 128)
        self.fc4 = PrunableLinear(128, 10)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)           # flatten
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        return self.fc4(x)

    def prunable_layers(self):
        """Yield all PrunableLinear sub-modules."""
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m

    def total_sparsity_loss(self) -> torch.Tensor:
        """
        Sum of sigmoid gate values across ALL prunable layers.
        Minimising this (via L1 penalty) drives gates → 0, pruning weights.
        """
        return sum(layer.sparsity_loss() for layer in self.prunable_layers())

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """Weighted-average sparsity across all prunable layers."""
        total_weights = 0
        pruned_weights = 0
        for layer in self.prunable_layers():
            n = layer.weight.numel()
            gates = torch.sigmoid(layer.gate_scores).detach()
            pruned_weights += (gates < threshold).sum().item()
            total_weights  += n
        return pruned_weights / total_weights if total_weights > 0 else 0.0


# ─────────────────────────────────────────────
# PART 3 – Data Loading
# ─────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128):
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root="./data", train=True,  download=True, transform=transform_train)
    test_set  = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test)

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = torch.utils.data.DataLoader(
        test_set,  batch_size=256,        shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, test_loader


# ─────────────────────────────────────────────
# PART 3 – Training Loop
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, lambda_sparse, device):
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        # Total Loss = CrossEntropy + λ * L1(gates)
        cls_loss  = F.cross_entropy(outputs, labels)
        spar_loss = model.total_sparsity_loss()
        loss      = cls_loss + lambda_sparse * spar_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct      += predicted.eq(labels).sum().item()
        total        += inputs.size(0)

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        _, predicted = model(inputs).max(1)
        correct += predicted.eq(labels).sum().item()
        total   += inputs.size(0)
    return 100.0 * correct / total


# ─────────────────────────────────────────────
# PART 3 – Experiment Runner
# ─────────────────────────────────────────────

def run_experiment(lambda_sparse: float,
                   num_epochs: int = 20,
                   device_str: str = "auto") -> dict:
    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else "cpu"
    )
    print(f"\n{'='*55}")
    print(f"  λ = {lambda_sparse}   |   device = {device}   |   epochs = {num_epochs}")
    print(f"{'='*55}")

    train_loader, test_loader = get_cifar10_loaders()

    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, lambda_sparse, device)
        val_acc = evaluate(model, test_loader, device)
        sparsity = model.overall_sparsity()
        scheduler.step()
        print(f"  Epoch {epoch:02d}/{num_epochs} | "
              f"loss={train_loss:.4f} | train_acc={train_acc:.1f}% | "
              f"val_acc={val_acc:.1f}% | sparsity={sparsity*100:.1f}% | "
              f"{time.time()-t0:.1f}s")

    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = model.overall_sparsity()

    # Collect all gate values for plotting
    all_gates = []
    for layer in model.prunable_layers():
        g = torch.sigmoid(layer.gate_scores).detach().cpu().numpy().flatten()
        all_gates.append(g)
    all_gates = np.concatenate(all_gates)

    return {
        "lambda": lambda_sparse,
        "test_accuracy": final_acc,
        "sparsity": final_sparsity * 100,
        "gate_values": all_gates,
        "model": model,
    }


# ─────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────

def plot_gate_distribution(results: list, save_path: str = "gate_distribution.png"):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4), sharey=False)
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        lam = res["lambda"]
        gates = res["gate_values"]
        ax.hist(gates, bins=60, color="steelblue", edgecolor="white", linewidth=0.4)
        ax.set_title(f"λ = {lam}\nAcc={res['test_accuracy']:.1f}%  "
                     f"Sparsity={res['sparsity']:.1f}%", fontsize=11)
        ax.set_xlabel("Gate Value", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2,
                   label="Prune threshold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Distribution of Final Gate Values per λ", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[✓] Gate distribution plot saved → {save_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    LAMBDAS    = [1e-5, 1e-4, 1e-3]   # low / medium / high sparsity penalty
    NUM_EPOCHS = 20

    all_results = []
    for lam in LAMBDAS:
        res = run_experiment(lambda_sparse=lam, num_epochs=NUM_EPOCHS)
        all_results.append(res)

    # Summary table
    print("\n" + "="*55)
    print("  RESULTS SUMMARY")
    print("="*55)
    print(f"  {'Lambda':<12} {'Test Acc (%)':>14} {'Sparsity (%)':>14}")
    print(f"  {'-'*40}")
    for r in all_results:
        print(f"  {r['lambda']:<12} {r['test_accuracy']:>14.2f} {r['sparsity']:>14.2f}")

    # Best model = highest accuracy
    best = max(all_results, key=lambda r: r["test_accuracy"])
    print(f"\n  Best model: λ = {best['lambda']}  |  "
          f"Acc = {best['test_accuracy']:.2f}%  |  "
          f"Sparsity = {best['sparsity']:.2f}%")

    # Plot gate distributions
    plot_gate_distribution(all_results, save_path="gate_distribution.png")
