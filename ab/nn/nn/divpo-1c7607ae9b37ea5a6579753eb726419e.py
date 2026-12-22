import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expand_ratio=1):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * expand_ratio, kernel_size, stride, padding, groups=in_channels if expand_ratio != 1 else 1),
            nn.BatchNorm2d(out_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_channels * expand_ratio, out_channels, 1),
            nn.BatchNorm2d(out_channels)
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer1 = nn.Sequential(Block(32, 32, expand_ratio=3), nn.MaxPool2d(2, 2))
        self.layer2 = nn.Sequential(Block(32, 64, 3, padding=1, stride=2), nn.MaxPool2d(2, 2))
        self.layer3 = nn.Sequential(Block(64, 128, 3, padding=1, stride=2), nn.MaxPool2d(2, 2))
        self.layer4 = nn.Sequential(Block(128, 256, 3, padding=1, stride=2), nn.AdaptiveAvgPool2d((6, 6)))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return super().__repr__() + f'(params: {sum(p.numel() for p in self.parameters())})'

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 4, 'Image shapes must be in format (B, C, H, W) or (C, H, W) for single-batch inputs'
    assert shape[0] in {1, 3}, 'First dimension must be 1 or 3 for grayscale or RGB images'

def get_model(in_shape, out_shape, prm, device):
    check_shape(in_shape)
    network_class = Net
    model = network_class(in_shape, out_shape, prm, device)
    return model