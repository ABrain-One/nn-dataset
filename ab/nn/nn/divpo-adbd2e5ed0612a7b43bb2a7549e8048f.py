import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.layer1 = nn.Sequential(
            Block(64, 64),
            Block(64, 64)
        )
        self.layer2 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128)
        )
        self.layer3 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.layer4 = nn.Sequential(
            Block(256, 512, stride=2),
            Block(512, 512)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return "Tiny EfficientNet (CIFAR-100)"

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 2, shape
    assert isinstance(shape[0], int) and isinstance(shape[1], int), shape
    assert shape[0] in {1, 3}, shape
    assert shape[1] in {32, 64}, shape

def supported_hyperparameters():
    return {'lr', 'momentum'}

def validate_prm(prm):
    assert isinstance(prm, dict), prm
    assert set(prm.keys()) <= set(supported_hyperparameters()), prm
    assert all(isinstance(x, (int, float)) for x in prm.values()), prm

def get_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    assert isinstance(out_shape, (list, tuple))
    assert len(out_shape) == 1, out_shape
    assert isinstance(out_shape[0], int) and out_shape[0] > 0, out_shape
    validate_prm(prm)

    model = Net(in_shape, out_shape, prm, device)
    model.set_pruning_config(pruning_config)
    model.set_sparsity(sparsity)
    model.set_sparsity_decay(sparsity_decay)
    model.set_sparsity_step(sparsity_step)
    model.set_sparsity_change(sparsity_change)
    model.set_sparsity_update_interval(sparsity_update_interval)
    model.set_sparsity_update_interval_counter(sparsity_update_interval_counter)
    model._build()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params <= 500000, total_params
    return model