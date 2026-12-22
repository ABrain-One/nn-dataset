import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            Block(32, 64, kernel_size=3, stride=1, groups=32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, kernel_size=3, stride=1, groups=64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(128, 256, kernel_size=3, stride=1, groups=128),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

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
            weight_decay=prm.get('weight_decay', 0.0005)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return "TinyNet (edge-friendly, params <= 500K)"

def check_shape(shape):
    assert isinstance(shape, tuple)
    assert len(shape) in (1, 3)
    assert isinstance(shape[0], int)
    if len(shape) == 3:
        assert shape[0] in (1, 3)

def validate_prm(prm):
    assert isinstance(prm, dict)
    assert set(prm.keys()).issubset({'lr', 'momentum', 'weight_decay'})
    assert 0 < prm['lr'] <= 0.1
    assert 0.8 <= prm['momentum'] < 1.0

def generate_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    assert isinstance(out_shape, tuple) and len(out_shape) == 1 and isinstance(out_shape[0], int)
    validate_prm(prm)

    model = Net(
        in_shape,
        out_shape,
        prm,
        device=torch.device('cpu')
    )
    # Estimate strict total params below the limit
    model_size_limit = 500000  # target
    actual_size = sum(p.numel() for p in model.parameters())
    for _ in range(5):  # repeat a few times to ensure the model can fit within the limit
        try:
            model.classifier = nn.Linear(actual_size, out_shape[0])  # adjust last classifier
            actual_size = sum(p.numel() for p in model.parameters())
        except Exception as e:
            # print(e)  # for debugging, do NOT emit exceptions
            break  # stop if failed to adjust size
    assert actual_size <= model_size_limit, f"Failed to fit model within size limit (actual: {actual_size}, limit: {model_size_limit})"
    return model