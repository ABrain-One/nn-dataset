import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_conn = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim,
                      bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_conn:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(64, 160, stride=2, expand_ratio=6),
            InvertedResidual(160, 240, stride=2, expand_ratio=6),
            InvertedResidual(240, 320, stride=1, expand_ratio=6)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(320 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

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

# This is the primary configuration template, which defines the following functions:
#   - build(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> Net
#   - train_profile(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> tuple
#   - infer_profile(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> tuple
#   - supported_hyperparameters() -> set[str]
#   - hyper_space(self, key: str) -> torch.Tensor

# Copy this block (but not the class definition) and wrap around your implementation
# to create a single-file definition for a TrainableModule. It should include all
# these methods and define the following PROPERTY outside the class:
#     @property
#     def train_class(self):
#         return TrainableModuleWrapper
# A valid class definition will NOT include any other class definitions (e.g., class A, class B).

# Note: the primary class definition must include all methods in the following format:
#     def __init__(self, config, rank: int, *args, **kwargs):
#         super().__init__(*args, **kwargs)
#         self.config = config
#         self.device = torch.device(f'cuda:{rank}')
#     def learn(self, train_data): ...
#     def train_profile(self, in_shape, out_shape, prm, device): ...
#     def infer_profile(self, in_shape, out_shape, prm, device): ...
#     @property
#     def train_class(self): ...
#     def build(self, in_shape, out_shape, prm, device):
#         return self._build_core(in_shape, out_shape, prm, device)
#     def hyper_space(self, key): ...
#     def supported_hyperparameters(self): ...
#     def _build_core(self, *args, **kwargs): ...
#     @property
#     def module(self):
#         return self._module
#     @property
#     def train_cls(self):
#         return torch.nn.Module
#     @property
#     def train_loop(self):
#         return TrainLoop

# You may need to define a helper class for your module wrapper (e.g.,
# class TrainableModuleWrapper(nn.Module)).
# If you don't need a wrapper, you may define an empty class:
# class TrainableModuleWrapper(nn.Module):
#     def __init__(self): pass
#     def forward(self, *args): pass
#     def train_setup(self, prm): pass
#     def learn(self, *args): pass
#     def to(self, *args, **kwargs): pass
#     @property
#     def module(self): return None
#     @property
#     def train_loop(self): return None
#     @property
#     def device(self): return None
#     @property
#     def device_type(self): return 'cpu'
#     @property
#     def dtype(self): return torch.float32
#     @property
#     def strict_eval(self): return True
#     @property
#     def num_classes(self): return 100
#     @property
#     def channels(self): return 3
#     @property
#     def resolution(self): return 32
#     @property
#     def train_input_size(self): return (224, 224)
#     @property
#     def train_crop_size(self): return (224, 224)
#     @property
#     def train_pixel_std(self): return 255.0
#     @property
#     def train_pixel_mean(self): return [128.0, 128.0, 128.0]
#     @property
#     def train_mean_dtype(self): return torch.float32
#     @property
#     def train_device(self): return torch.device('cpu')
#     @property
#     def train_device_type(self): return 'cpu'
#     @property
#     def train