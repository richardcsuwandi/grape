"""Benchmarks, datasets, models, and objectives for GRAPE experiments.

Includes:
  - Black-box attack configs / data / models / objectives
  - BOLT prompt-optimization task adapters
"""
import os
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms


# =============================================================================
# Attack dataset configs
# =============================================================================
@dataclass
class DatasetConfig:
    name: str
    checkpoint: str
    eps: float
    query_budget: int


DATASETS = {
    "mnist": DatasetConfig(
        name="mnist",
        checkpoint="checkpoints/mnist_cnn.pt",
        eps=0.3,
        query_budget=2000,
    ),
    "cifar10": DatasetConfig(
        name="cifar10",
        checkpoint="checkpoints/cifar10_resnet18.pt",
        eps=0.2,
        query_budget=4000,
    ),
}


# =============================================================================
# Attack data loading
# =============================================================================
def get_test_dataset(dataset, data_dir="./data"):
    dataset = dataset.lower()
    if dataset == "mnist":
        tfm = transforms.ToTensor()
        return datasets.MNIST(data_dir, train=False, download=True, transform=tfm)
    elif dataset == "cifar10":
        tfm = transforms.ToTensor()
        return datasets.CIFAR10(data_dir, train=False, download=True, transform=tfm)
    raise ValueError(f"unknown dataset: {dataset}")


@torch.no_grad()
def sample_correctly_classified(dataset_name, model, device="cpu", n_samples=5,
                                 seed=0, data_dir="./data"):
    """Select `n_samples` test images that the model already classifies correctly."""
    ds = get_test_dataset(dataset_name, data_dir)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(ds), generator=g)

    model = model.to(device).eval()
    picked = []
    for idx in perm.tolist():
        image, label = ds[idx]
        logits = model(image.unsqueeze(0).to(device))
        pred = logits.argmax(dim=1).item()
        if pred == label:
            picked.append((idx, image, label))
        if len(picked) >= n_samples:
            break
    return picked


# =============================================================================
# Target models
# =============================================================================
class MNIST_CNN(nn.Module):
    """Small CNN classifier for MNIST (28x28x1, 10 classes)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet18_CIFAR(nn.Module):
    """CIFAR-style ResNet-18 (3x3 stem, no initial max-pool)."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.linear = nn.Linear(512, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.linear(out)


def load_model(dataset, checkpoint_path, device="cpu"):
    dataset = dataset.lower()
    if dataset == "mnist":
        model = MNIST_CNN()
    elif dataset == "cifar10":
        model = ResNet18_CIFAR()
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


# =============================================================================
# Attack objective
# =============================================================================
def clip_linf(x, eps):
    return x.clamp(-eps, eps)


class AttackObjective:
    """Untargeted black-box attack objective (C&W-style margin loss).

    L(x) = logit_true(image + x) - max_{j != true} logit_j(image + x)
    Success (misclassification) once L(x) < 0.
    """

    def __init__(self, model, image, true_label, eps, device="cpu"):
        self.model = model.to(device).eval()
        self.device = device
        self.image = image.to(device)
        self.true_label = int(true_label)
        self.eps = float(eps)
        self.d = image.numel()
        self.reset()

    def reset(self):
        self.num_queries = 0
        self.success = False
        self.first_success_query = None
        self.best_loss = float("inf")
        self.loss_history = []

    @torch.no_grad()
    def _forward(self, x_batch):
        n = x_batch.shape[0]
        imgs = (self.image.view(1, -1) + x_batch).view(n, *self.image.shape)
        imgs = imgs.clamp(0.0, 1.0)
        return self.model(imgs)

    def __call__(self, x, count_query=True):
        """x: (d,) or (n, d) perturbation tensor in pixel space."""
        single = x.dim() == 1
        x_batch = x.unsqueeze(0) if single else x
        x_batch = clip_linf(x_batch.to(self.device), self.eps)
        logits = self._forward(x_batch)
        true_logit = logits[:, self.true_label]
        masked = logits.clone()
        masked[:, self.true_label] = -float("inf")
        other_max = masked.max(dim=1).values
        loss = true_logit - other_max

        if count_query:
            for l in loss.tolist():
                self.num_queries += 1
                self.loss_history.append(l)
                if l < self.best_loss:
                    self.best_loss = l
                if not self.success and l < 0:
                    self.success = True
                    self.first_success_query = self.num_queries

        return loss.squeeze(0) if single else loss


class DomainRescaler:
    """Maps optimizer-space u in [0, scale]^d to attack-space x in [-eps, eps]^d."""

    def __init__(self, eps, d, scale=10.0):
        self.eps = eps
        self.d = d
        self.scale = scale

    def to_attack_space(self, u):
        return (u / self.scale) * 2 * self.eps - self.eps

    def to_opt_space(self, x):
        return (x + self.eps) / (2 * self.eps) * self.scale

    def center(self):
        return torch.full((self.d,), self.scale / 2)


# =============================================================================
# BOLT prompt-opt / LLM tasks (lazy-loaded so attack runs need no bolt)
# =============================================================================
_BOLT = None
_TASKS = None


def _get_bolt():
    """Import vendored bolt-bench on first use."""
    global _BOLT
    if _BOLT is None:
        bolt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bolt-bench")
        if bolt_dir not in sys.path:
            sys.path.insert(0, bolt_dir)
        import bolt as bolt_pkg  # noqa: E402

        _BOLT = bolt_pkg
    return _BOLT


def _get_tasks():
    """Build the BOLT task registry (requires bolt-bench)."""
    global _TASKS
    if _TASKS is None:
        bolt_pkg = _get_bolt()
        _TASKS = {
            "hpo": dict(
                cls=bolt_pkg.HPO,
                kwargs=dict(noise_std=0.001),
            ),
            "hpo_mf_token": dict(
                cls=bolt_pkg.HPOMultiFidelityToken,
                kwargs=dict(noise_std=0.001),
                fixed_dims={7: 1.0},
            ),
            "hpo_mf_model": dict(
                cls=bolt_pkg.HPOMultiFidelityModel,
                kwargs=dict(noise_std=0.001),
                fixed_dims={7: 1},
            ),
            "dm_curriculum": dict(
                cls=bolt_pkg.DMCurriculum,
                kwargs=dict(noise_std=0.001),
                simplex_groups=[[0, 1, 2], [3, 4, 5]],
            ),
            "dm_curriculum_het": dict(
                cls=bolt_pkg.DMCurriculumHet,
                kwargs=dict(),
                simplex_groups=[[0, 1, 2], [3, 4, 5]],
            ),
            "dm_curriculum_mo": dict(
                cls=bolt_pkg.DMCurriculumMO,
                kwargs=dict(noise_std=0.001),
                simplex_groups=[[0, 1, 2], [3, 4, 5]],
                scalarize="mean",
            ),
            "po128": dict(cls=bolt_pkg.PO128, kwargs=dict(noise_std=0.001)),
            "po256": dict(cls=bolt_pkg.PO256, kwargs=dict(noise_std=0.001)),
            "po512": dict(cls=bolt_pkg.PO512, kwargs=dict(noise_std=0.001)),
            "po768": dict(cls=bolt_pkg.PO768, kwargs=dict(noise_std=0.001)),
        }
    return _TASKS


def list_tasks():
    """Return the sorted list of available BOLT task names."""
    return sorted(_get_tasks().keys())


class BoltObjective:
    """Wraps a BOLT `LLMTestProblem` as a maximization objective callable."""

    def __init__(self, task_name: str, device=torch.device("cpu"), dtype=torch.double):
        tasks = _get_tasks()
        if task_name not in tasks:
            raise ValueError(f"unknown BOLT task '{task_name}'. available: {list_tasks()}")

        cfg = tasks[task_name]
        self.task_name = task_name
        self.device = device
        self.dtype = dtype

        self.prob = cfg["cls"](negate=False, dtype=dtype, **cfg.get("kwargs", {})).to(device)

        self.full_dim = self.prob.dim
        self.discrete_inds = list(getattr(self.prob, "discrete_inds", []))
        self.categorical_inds = list(getattr(self.prob, "categorical_inds", []))
        self.simplex_groups = cfg.get("simplex_groups", [])
        self.fixed_dims = cfg.get("fixed_dims", {})
        self.scalarize = cfg.get("scalarize", None)

        self.full_bounds = torch.tensor(
            self.prob._bounds, dtype=dtype, device=device
        )

        self.free_inds = [i for i in range(self.full_dim) if i not in self.fixed_dims]
        self.dim = len(self.free_inds)
        self.bounds = self.full_bounds[self.free_inds].T.contiguous()
        self.optimal_value = getattr(self.prob, "_optimal_value", None)

    def _to_full(self, x_free: torch.Tensor) -> torch.Tensor:
        n = x_free.shape[0]
        X = torch.zeros(n, self.full_dim, dtype=self.dtype, device=self.device)
        X[:, self.free_inds] = x_free
        for idx, val in self.fixed_dims.items():
            X[:, idx] = val

        for i in self.discrete_inds + self.categorical_inds:
            lo, hi = self.full_bounds[i]
            X[:, i] = X[:, i].round().clamp(lo, hi)

        for group in self.simplex_groups:
            vals = X[:, group].clamp(min=0.0)
            s = vals.sum(dim=1, keepdim=True)
            s = torch.where(s <= 1e-8, torch.ones_like(s), s)
            X[:, group] = vals / s

        return X

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(x, dtype=self.dtype, device=self.device)
        if x.dim() == 1:
            x = x.unsqueeze(0)

        X_full = self._to_full(x)

        with torch.no_grad():
            y = self.prob(X_full)

        y = y.view(X_full.shape[0], -1)
        if y.shape[1] > 1:
            if self.scalarize == "mean":
                y = y.mean(dim=1, keepdim=True)
            else:
                raise ValueError(
                    f"task '{self.task_name}' has {y.shape[1]} objectives; "
                    "set `scalarize='mean'` in TASKS to use it with single-objective optimizers"
                )
        return y.view(-1)


def build_bolt_task(task_name: str, device=torch.device("cpu"), dtype=torch.double):
    """Build a BOLT task ready to feed to a local optimizer.

    Returns:
        objective, bounds, optimal_value, dim
    """
    objective = BoltObjective(task_name, device=device, dtype=dtype)
    return objective, objective.bounds, objective.optimal_value, objective.dim


def get_objective(task, **kwargs):
    """Build a BOLT prompt/LLM objective by task name.

    Returns (objective, bounds, optimal_value, dim).
    Extra kwargs are forwarded to `build_bolt_task` (e.g. device, dtype).
    """
    return build_bolt_task(task, **kwargs)
