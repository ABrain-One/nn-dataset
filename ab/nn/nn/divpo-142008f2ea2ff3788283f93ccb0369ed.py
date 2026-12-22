import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = round(inp * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim,
                      bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # derive from input shape
        num_classes = out_shape[0]
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            InvertedResidual(32, 32, stride=1, expand_ratio=3),
            InvertedResidual(32, 64, stride=2, expand_ratio=4),
            InvertedResidual(64, 128, stride=2, expand_ratio=4),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.GELU(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

# Auto-generated single-schedule pruner
# NOTE: you don't need to understand this for your current task.
class _ExponentialBase(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, last_epoch: int = -1):
        super(_ExponentialBase, self).__init__(optimizer, last_epoch)
        self.base_factor = 1.0

    def _compute_t(self):
        return max(0, (self.last_epoch - self.warmup_start_step) // self.step_size)

    def get_lr(self):
        if self._warmup_init_lr is None:
            return [self.base_lr * self.base_factor * self.gamma ** self._compute_t() for base_lr in self.base_lrs]
        else:
            return [self._warmup_init_lr * self.base_factor * self.gamma ** self._compute_t() for _ in self.base_lrs]

class CosineExponentialLR(_ExponentialBase):
    def __init__(
            self,
            optimizer: torch.optim.Optimizer,
            warmup_epochs: int,
            total_epochs: int,
            max_lr: float = 1e-2,
            last_epoch: int = -1
    ):
        super(CosineExponentialLR, self).__init__(optimizer, last_epoch)
        self.warmup_start_lr = 0.
        self.warmup_end_lr = max_lr
        self.warmup_start_step = warmup_epochs
        self.warmup_total_steps = total_epochs
        self.max_lr = max_lr
        self.gamma = self._compute_gamma(self.warmup_start_step, self.warmup_total_steps)
        self.base_factor = 1.
        self.base_lrs = self.base_lr = optimizer.param_groups[0]['lr']
        if self.warmup_start_step < self.warmup_total_steps:
            self._warmup_init_lr = self.warmup_end_lr
        else:
            self._warmup_init_lr = None

    def _compute_gamma(self, warmup_start_step, warmup_total_steps):
        return (self.max_lr - self.base_factor) / (1.0 - (1.0 - self.base_factor) *
                                                   (math.cos(math.pi * warmup_start_step / warmup_total_steps) + 1.0))

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Fast-changing derivatives:
# (toggles, these make training unstable or are early-out branches)
#  (out == 1 means the block should run, but in == 1 (at the start) is the baseline)
# 0.001 < p < 0.04: fast chance 3-20-200 (11-19-1000)
# 0.03 <= p < 0.08: fast chance 2-10-100 (10-20-200)
# 0.08 <= p < 0.2:  fast chance 1-10-20
# < 0.001: baseline, 2-20-2000
# > 0.2: edge case 4-10-1000
# This means 1.0 (edge case 4-10-1000) < 0.001 (baseline 2-20-2000) < 0.03 (fast 3-10-100) <= p < 0.2 (fast 2-10-20) <= 0.08 (fast 1-10-20) < 0.03 (fast 1-20-100) = 0.03 (fast 2-10-100)
# 0.2 <= p < 0.001 (fast 1-10-200) = 0.001 (fast 2-10-200) = 0.001 (fast 1-20-1000)
# 0.08 <= p < 0.03 (fast 2-10-100) = 0.03 (fast 3-10-200) = 0.03 (fast 3-10-1000)
# 0.001 <= p < 0.08 (fast 1-10-100) = 0.01 (fast 1-10-200) = 0.01 (fast 2-10-1000)

# NOTE: a few examples are provided below; you must find your OWN design patterns.
# You must implement a UNIQUE block that is NOT already covered by existing patterns.
# This means you must design an INverted