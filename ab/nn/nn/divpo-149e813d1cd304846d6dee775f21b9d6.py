import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_bn),
            nn.ReLU(inplace=True)
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_channels))
        self.layer = nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer1 = Block(32, 32, stride=2)
        self.layer2 = Block(32, 64, stride=2)
        self.layer3 = nn.Sequential(
            Block(64, 64),
            Block(64, 64)
        )
        self.layer4 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128)
        )
        self.layer5 = nn.Sequential(
            Block(128, 128),
            Block(128, 128)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avgpool(x)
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
        return "EdgeFriendlyNet"

def EdgeFriendlyNet(in_shape, out_shape, prm):
    """ Edge-friendly 500K-param ResNet-inspired model with BatchNorm, early downsampling """
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    # Bind params under top-level module (no .stem, .layer1, etc.)
    for k, v in model.state_dict().items():
        if k.startswith('layer1.'):
            model.state_dict()[k[len('layer1.'):]] = v
            del model.state_dict()[k]
        elif k.startswith('layer2.'):
            model.state_dict()[k[len('layer2.'):]] = v
            del model.state_dict()[k]
    delattr(model, 'layer1')
    delattr(model, 'layer2')
    # Total params:
    params = sum(p.numel() for p in model.parameters())
    assert params <= 500000, params
    return model