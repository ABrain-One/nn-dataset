import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from input shape
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.layer1 = self._make_layer(64, 64, stride=1)
        self.layer2 = self._make_layer(64, 128, stride=2)
        self.layer3 = self._make_layer(128, 256, stride=2)
        self.layer4 = self._make_layer(256, 512, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, 2):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        return x

def check_shape(shape):
    return len(shape) == 4 and shape[1] in {1, 3}

def supported_input_sizes():
    return [(3, 32, 32), (1, 32, 32)]

def validate_shape(in_shape):
    if len(in_shape) not in {2, 3, 4}:
        raise ValueError("in_shape must have either 2 (channels, height, width) or 3 (height, width, channels) or 4 (batch, channels, height, width) elements")
    if len(in_shape) == 3 and in_shape[0] in {1, 3}:
        return in_shape[::-1] if in_shape[0] == 1 else in_shape
    if len(in_shape) == 4 and in_shape[1] in {1, 3}:
        return in_shape
    raise ValueError("Invalid image shape (expected 1x32x32 or 32x32x3 or 32x32)")

def build_model(in_shape, out_shape, prm):
    prm = prm or {}
    in_shape = validate_shape(in_shape)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    weight_decay = prm.get('weight_decay', 0.0)
    if weight_decay:
        decay_params = []
        no_decay_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if '.bn.' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        assert len(decay_params) == len(list(model.parameters())) - len(no_decay_params)
        optimizer_grouped_parameters = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0}
        ]
        model.optimizer = torch.optim.SGD(
            optimizer_grouped_parameters,
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
    elif 'weight_decay' in prm:
        model.optimizer = torch.optim.SGD(
            model.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0)
        )
    else:
        model.optimizer = torch.optim.SGD(
            model.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
    assert model.optimizer is not None
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) <= 500000
    return model