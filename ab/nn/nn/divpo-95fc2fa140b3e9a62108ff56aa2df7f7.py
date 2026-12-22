import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, expansion_ratio: float = 1.0, stride: int = 1):
        super().__init__()
        hidden_dim = int(in_channels * expansion_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.expand_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        ) if expansion_ratio != 1.0 else nn.Identity()

        self.conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.project_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ) if stride == 1 and in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.expand_conv(x)
        x = self.conv(x)
        x = self.project_conv(x)
        return x + identity if self.use_res_connect else x

class Net(nn.Module):
    def __init__(self, in_shape: tuple[int, int, int, int], out_shape: tuple[int], prm: dict[str, float], device: str) -> None:
        super().__init__()
        self.device = device
        self.num_classes = num_classes = out_shape[0]
        self.in_channels = in_channels = in_shape[1]

        # First layer takes in_channels from in_shape[1] since in_shape is (batch, channels, height, width):
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_act = nn.ReLU(inplace=True)

        self.features = self._make_features([32, 64, 128], strides=[1, 2, 2], expansion_ratios=[1, 2, 2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Use prm.get('dropout', 0.0) or prm.get('weight_decay', 0.0) ONLY if you also list them in supported_hyperparameters
        self.dropout_rate = prm.get('dropout', 0.0)
        if self.dropout_rate > 0:
            self.dropout = nn.Dropout(self.dropout_rate)

    def _make_features(self, out_channels_list: list[int], strides: list[int], expansion_ratios: list[float]) -> nn.Sequential:
        layers = []
        prev_out_channels, prev_stride = 32, 1
        for out_channels, stride, exp_ratio in zip(out_channels_list, strides, expansion_ratios):
            layers.append(Block(prev_out_channels, out_channels, expansion_ratio=exp_ratio, stride=stride))
            prev_out_channels, prev_stride = out_channels, stride
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_act(self.stem_bn(self.stem(x)))
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        if self.dropout_rate > 0:
            x = self.dropout(x)
        return self.classifier(x)

    def train_setup(self, prm: dict[str, float]):
        # Move to device and create optimizer/criterion
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        if self.dropout_rate > 0:
            self.optimizer.add_param_group({'params': self.dropout.parameters(), 'lr': prm.get('lr', 0.01)})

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