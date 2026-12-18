"""The classifier, shared so training saves it and the backend rebuilds it from the same definition."""

import torch
from torch import nn


# names, not classes, so checkpoints store a plain string: torch.load's weights_only mode refuses pickled classes
# sigmoid is the classic contrast: its gradient is at most 0.25 and near 0 when saturated, so deeper stacks learn slowly
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU, "sigmoid": nn.Sigmoid}


class VoxelMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden: int | list[int],
        n_classes: int,
        dropout: float = 0.5,
        activation: str = "relu",
    ):
        super().__init__()
        # an int is the level-1 form (one hidden layer); its checkpoint stores hidden=256, so both forms must load
        sizes = [hidden] if isinstance(hidden, int) else list(hidden)
        # hw2 requires at least one hidden layer; with none this would be logistic regression
        if not sizes or any(h < 1 for h in sizes):
            raise ValueError(f"need at least one hidden layer of positive size, got {hidden!r}")
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; choose from {sorted(ACTIVATIONS)}")
        layers, width = [], in_features
        for h in sizes:
            # without a nonlinearity, stacked linear layers collapse into one, and this would be logistic regression again
            # dropout after every hidden layer: about 1M weights vs. 3,392 training objects; active only in train mode
            layers += [nn.Linear(width, h), ACTIVATIONS[activation](), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, n_classes))
        # one hidden layer gives linear, activation, dropout, linear: indices 0 and 3, the same keys as the level-1 checkpoint
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # returns logits, not probabilities: CrossEntropyLoss applies log-softmax itself, so a softmax here would be applied twice
        # the backend applies softmax when it needs probabilities to display
        return self.net(x)


class PointNet(nn.Module):
    """vanilla pointnet classifier (qi et al. 2017, fig. 2 without the t-nets)."""

    def __init__(self, n_classes: int, dropout: float = 0.3, use_scale: bool = False):
        super().__init__()

        def shared(c_in: int, c_out: int) -> list[nn.Module]:
            # kernel_size=1 transforms each point on its own with the same weights: a shared mlp, not a spatial convolution
            # biases are redundant before batch norm, but kept so the parameter count matches the paper's
            return [nn.Conv1d(c_in, c_out, kernel_size=1), nn.BatchNorm1d(c_out), nn.ReLU()]

        # two blocks, as in fig. 2: the full model puts the feature t-net between them,
        # and the segmentation network reuses the 64-dim per-point features that come out of the first
        self.point_mlp1 = nn.Sequential(*shared(3, 64), *shared(64, 64))
        self.point_mlp2 = nn.Sequential(*shared(64, 64), *shared(64, 128), *shared(128, 1024))
        self.head = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            # the paper's keep probability 0.7, on the 256-unit layer only
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )
        # hw3: one extra input, the object's scale feature, joining the global feature at the head's first layer
        self.use_scale = use_scale
        if use_scale:
            # from zeros and created last: no random numbers are drawn, so for the same seed every other weight and the dropout
            # stream start exactly as in the baseline, and at step one the model is the baseline; only learning can make them differ
            # zero is safe here (it would not be for a hidden layer): the gradient, d(loss)/dz times the scale, is nonzero, so it learns
            self.scale_weight = nn.Parameter(torch.zeros(512, 1))

    def forward(self, x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
        # loud both ways: a scale model fed no scale, or a baseline fed one, would otherwise run and quietly mean something else
        if self.use_scale != (scale is not None):
            raise ValueError(f"use_scale={self.use_scale} but scale was {'not ' if scale is None else ''}given")
        # loader gives (batch, points, xyz); conv1d and batchnorm1d want channels in dim 1
        x = x.transpose(1, 2)
        # (batch, 64, points): local per-point features
        x = self.point_mlp1(x)
        # (batch, 1024, points)
        x = self.point_mlp2(x)
        # max over points is a symmetric function, so the global feature can't depend on point order
        x = x.amax(dim=2)
        if self.use_scale:
            # head[0] is Linear(1024, 512); adding scale_weight times the scale to its output is exactly a Linear(1025, 512)
            # on [global feature, scale], written so the 1024 shape columns keep the baseline's weights and init
            z = self.head[0](x) + scale @ self.scale_weight.T
            return self.head[1:](z)
        # logits, as in VoxelMLP: CrossEntropyLoss applies log-softmax itself
        return self.head(x)
    

def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """indices of each point's k nearest neighbors, (batch, points, k), measured in whatever space x's channels are."""
    # -|a - b|^2 = 2 a·b - |a|^2 - |b|^2: one matmul instead of a (batch, points, points, channels) difference tensor
    inner = 2 * torch.matmul(x.transpose(1, 2), x)
    sq = (x**2).sum(dim=1, keepdim=True)
    neg_dist = inner - sq - sq.transpose(1, 2)
    # largest negative distance = nearest; each point finds itself first (distance 0), as in the authors' code
    return neg_dist.topk(k, dim=-1).indices


def edge_features(x: torch.Tensor, k: int) -> torch.Tensor:
    """(batch, channels, points) -> (batch, 2 * channels, points, k): one (x_j - x_i, x_i) feature per edge i -> j."""
    batch, channels, n = x.shape
    idx = knn(x, k)
    # flatten the batch so one index tensor can address every point; the offset keeps each object's neighbors inside it
    flat = (idx + torch.arange(batch, device=x.device).view(-1, 1, 1) * n).view(-1)
    points = x.transpose(1, 2).reshape(batch * n, channels)
    neighbors = points[flat].view(batch, n, k, channels)
    # expand is a view, not a copy; the cat below is where memory is actually spent
    center = x.transpose(1, 2).unsqueeze(2).expand(-1, -1, k, -1)
    # x_j - x_i is the local shape around the point (translation-free); x_i says where the point is. the paper's edge function
    feats = torch.cat([neighbors - center, center], dim=3)
    # channels into dim 1 for conv2d; contiguous so the conv doesn't work on a strided view
    return feats.permute(0, 3, 1, 2).contiguous()


class DGCNN(nn.Module):
    """dgcnn classifier (wang et al. 2019, fig. 3), layer sizes and defaults from the authors' pytorch code."""

    def __init__(self, n_classes: int, dropout: float = 0.5, k: int = 20, emb_dims: int = 1024):
        super().__init__()
        self.k = k

        def edge_conv(c_in: int, c_out: int) -> nn.Sequential:
            # 1x1 conv2d = the same small mlp on every edge; no bias because batch norm's shift replaces it (authors' code)
            # leaky relu 0.2 as in the authors' code; pointnet uses plain relu, one of the differences we inherit with the architecture
            return nn.Sequential(nn.Conv2d(2 * c_in, c_out, kernel_size=1, bias=False), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2))

        # first graph is built in xyz; each later one in the previous block's features, so "neighbors" can be far apart
        # in space but similar in role (e.g. the four legs of a table) — the "dynamic" in the name
        self.edge_convs = nn.ModuleList([edge_conv(3, 64), edge_conv(64, 64), edge_conv(64, 128), edge_conv(128, 256)])
        # 64 + 64 + 128 + 256 = 512: every block's output is kept (skip connections into one feature), not only the last
        self.conv5 = nn.Sequential(nn.Conv1d(512, emb_dims, kernel_size=1, bias=False), nn.BatchNorm1d(emb_dims), nn.LeakyReLU(0.2))
        self.head = nn.Sequential(
            # max and mean pooling concatenated, hence 2 * emb_dims (authors' code)
            nn.Linear(2 * emb_dims, 512, bias=False), nn.BatchNorm1d(512), nn.LeakyReLU(0.2), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.2), nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # loader gives (batch, points, xyz), as for pointnet; channels go in dim 1
        x = x.transpose(1, 2)
        block_outputs = []
        for conv in self.edge_convs:
            # max over the k edges of each point: symmetric, so neighbor order doesn't matter, as pointnet's max over points
            x = conv(edge_features(x, self.k)).amax(dim=3)
            block_outputs.append(x)
        x = self.conv5(torch.cat(block_outputs, dim=1))
        # both symmetric, so the global feature still can't depend on point order
        x = torch.cat([x.amax(dim=2), x.mean(dim=2)], dim=1)
        # logits, as for the other models
        return self.head(x)


# one short name per architecture, shared by train.py and the backend, so a checkpoint's "arch" can only rebuild the class that made it
MODELS = {"mlp": VoxelMLP, "pointnet": PointNet, "dgcnn": DGCNN}