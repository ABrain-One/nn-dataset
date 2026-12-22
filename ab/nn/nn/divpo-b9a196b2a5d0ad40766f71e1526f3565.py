import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels
        layers = []
        # Expand
        if expand_ratio != 1:
            layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True)
                )
            )
        # Depthwise
        layers.append(
            nn.Sequential(
                nn.Conv2d(hidden_dim if expand_ratio != 1 else in_channels, hidden_dim, 3, stride, 1,
                          groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            )
        )
        # Project
        layers.append(
            nn.Sequential(
                nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expand_ratio=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, expand_ratio=3, stride=2),
            Block(64, 64, expand_ratio=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, expand_ratio=3, stride=2),
            Block(128, 128, expand_ratio=3),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Dropout(p=prm.get('dropout', 0.2))
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

def render_hyperparameters():
    return {'lr', 'momentum', 'dropout', 'weight_decay'}

def get_optimal_hyperparams(prm):
    prm = prm.copy()
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    prm['dropout'] = 0.2
    prm['weight_decay'] = 0.0005
    return prm

def get_train_parameters(prm):
    prm = prm.copy()
    prm['epochs'] = 10
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    prm['weight_decay'] = 0.0005
    prm['batch_size'] = 100
    return prm

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def get_input_resolution(in_shape, height_mult=1.0, width_mult=1.0):
    height = int(in_shape[1] * height_mult)
    width = int(in_shape[2] * width_mult)
    return height, width

def check_input_resolution_divisible(in_shape, height_div=32, width_div=32):
    height, width = get_input_resolution(in_shape)
    return height % height_div == 0 and width % width_div == 0

def get_closest_channels_to_target(target_channels, max_channels, divisible_by=8):
    closest_channels = max_channels
    for channels in reversed(range(max_channels + 1)):
        if channels % divisible_by == 0 and abs(channels - target_channels) <= abs(closest_channels - target_channels):
            closest_channels = channels
    return closest_channels

def generate_random_channels(max_channels, in_shape, height_mult, width_mult, target_channels=None, device=None):
    if target_channels is None:
        target_channels = get_closest_channels_to_target(target_channels, max_channels)
    height, width = get_input_resolution(in_shape, height_mult, width_mult)
    if not check_input_resolution_divisible(in_shape, height_div=target_channels, width_div=target_channels):
        raise ValueError("Input resolution must be divisible by target channels")
    return torch.randn((target_channels, height, width), device=device)

def generate_random_dropout_prob():
    return torch.rand(1).item()

def generate_random_hyperparameters(max_channels, in_shape, height_mult, width_mult, target_channels=None, device=None):
    prm = {}
    prm['lr'] = torch.tensor([0.01, 0.001, 0.0001]).uniform_().item()
    prm['momentum'] = torch.tensor([0.9, 0.8, 0.99]).uniform_().item()
    prm['dropout'] = generate_random_dropout_prob()
    prm['weight_decay'] = torch.tensor([0.0001, 0.0005, 0.001]).uniform_().item()
    prm['channels'] = get_closest_channels_to_target(target_channels, max_channels)
    prm['height_mult'] = height_mult
    prm['width_mult'] = width_mult
    prm['input_shape'] = generate_random