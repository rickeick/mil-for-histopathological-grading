import torch
import numpy as np
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from torchvision.models import DenseNet
from torchvision.models import DenseNet121_Weights as W121, densenet121
from torchvision.models import DenseNet161_Weights as W161, densenet161
from torchvision.models import DenseNet201_Weights as W201, densenet201

class HistDenseNet(nn.Module):
    def __init__(self,
            heads: list[int],
            out_features: int,
            aggregate: str|None,
            dropout: float,
            depth: str,
        ):
        super().__init__()
        network = self._load_net(depth)
        self.backbone = network.features
        self.pooling = self._set_pooling(aggregate, out_features)
        self.bottleneck = nn.Sequential(
            nn.Linear(network.classifier.in_features, out_features),
            nn.LayerNorm(out_features),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout*.5)
        )
        self.classifier = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(out_features, out_class)
            ) for out_class in heads
        ])
        self.aggregate = aggregate

    @staticmethod
    def _load_net(depth: str) -> DenseNet:
        models = {
            '121': (densenet121, W121.IMAGENET1K_V1),
            '161': (densenet161, W161.IMAGENET1K_V1),
            '201': (densenet201, W201.IMAGENET1K_V1),
        }
        if depth not in models:
            raise ValueError(f'DenseNet with depth {depth} not available')
        arch, weights = models[depth]
        return arch(weights=weights)

    @staticmethod
    def _set_pooling(aggregate: str|None, out_features: int) -> nn.Module|None:
        if aggregate is None or aggregate == 'avg':
            pooling = None
        elif aggregate == 'lse':
            pooling = LSEPooling(r=10.0)
        elif aggregate == 'att':
            pooling = AttentionPooling(out_features)
        else:
            raise ValueError('pooling must be None | "avg" | "lse" | "att"')
        return pooling

    def _get_features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        f = nn.functional.relu(f, inplace=True)
        f = nn.functional.adaptive_avg_pool2d(f, (1,1))
        f = torch.flatten(f, 1)
        f = self.bottleneck(f)
        return f

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        if self.aggregate:
            B, P, C, H, W = x.shape
            x = x.permute(1, 0, 2, 3, 4).contiguous().view(P*B, C, H, W)
        f = self._get_features(x)
        if self.aggregate:
            f = f.view(P, B, -1)
            f = self.pooling(f) if self.pooling else f.mean(0)
        y = [head(f) for head in self.classifier]
        return y, f

    def freeze_classifier_layers(self) -> None:
        for p in self.bottleneck.parameters():
            p.requires_grad = False
        for head in self.classifier:
            for p in head.parameters():
                p.requires_grad = False

    def freeze_backbone_layers(self) -> None:
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_all_layers(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def parameters_unfreeze(self):
        return filter(lambda p: p.requires_grad, self.parameters())


class AttentionPooling(nn.Module):
    def __init__(self, dim: int, hidden_dim: int=128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.attention(x)
        weights = torch.softmax(scores, 0)
        return (weights * x).sum(0)


class LSEPooling(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.r = r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m, _ = x.max(0, keepdim=True)
        x = torch.exp(self.r * (x - m))
        x = torch.log(x.mean(0)) / self.r + m.squeeze(0)
        return x


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor=None, gamma: float=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.view(-1, 1)
        log_probs = nn.functional.log_softmax(logits, 1)
        probs = torch.exp(log_probs)
        log_pt = log_probs.gather(1, targets).squeeze(1)
        pt = probs.gather(1, targets).squeeze(1)
        if self.alpha is not None:
            log_pt = self.alpha[targets.squeeze(1)] * log_pt
        loss = -((1 - pt) ** self.gamma) * log_pt
        return loss.mean()


def evaluate(
        model: nn.Module,
        loader: DataLoader,
        device: torch.device
    ) -> tuple[np.ndarray]:
    model.eval()
    y_true = list()
    y_pred = list()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs, _ = model(images)
            preds = torch.argmax(outputs[0], dim=1)
            y_pred.append(preds.cpu().numpy())
            y_true.append(labels.cpu().numpy())
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    return y_true, y_pred


def train(
        model : nn.Module,
        dataloader : DataLoader,
        optimizer: Optimizer,
        criterion: nn.Module,
        device: torch.device
    ) -> float:
    model.train()
    num_batches = loss_sum = 0.0
    for x, l in dataloader:
        x = x.to(device, non_blocking=True)
        l = l.to(device, non_blocking=True)
        y, _ = model(x)
        loss = criterion(y[0], l)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        num_batches += 1
        loss_sum += loss.item()
    return loss_sum / num_batches
