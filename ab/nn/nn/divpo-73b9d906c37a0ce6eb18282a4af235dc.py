import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(round(inp * expand_ratio))
        self.use_res_connect = self.stride == 1 and inp == oup

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                # pw
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(inplace=True),
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class EfficientNet(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(EfficientNet, self).__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            # EfficientNet-like block
            InvertedResidual(32, 16, 2, 2),
            # Adaptive average pooling
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(16, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.momentum_features = nn.Sequential(
            *list(self.features.children())[:-1],
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
        )

        self.momentum_classifier = nn.Linear(32, num_classes)
        for m in self.momentum_features.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.train_setup(prm)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)

    def momentum_forward(self, x):
        x = self.momentum_features(x)
        x = x.flatten(1)
        return self.momentum_classifier(x)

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

    def update_momentum(self, mu):
        for p, mp in zip(self.parameters(), self.momentum_features.parameters()):
            p.data.mul_(1.0 - mu).add_(mp.data, alpha=mu)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.efficientnet = EfficientNet(in_shape, out_shape, prm, device)
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.device = device

    def forward(self, x):
        # EfficientNet-like feature extraction
        # Use global average pooling instead of adaptive average pooling
        features = self.efficientnet.features(x)
        features = features.mean(dim=(2, 3))
        # Classifier output
        x = self.efficientnet.classifier(features)
        return x

    def train_setup(self, prm):
        self.efficientnet.train_setup(prm)
        self.optimizer = self.efficientnet.optimizer
        self.criteria = self.efficientnet.criteria

    def learn(self, train_data):
        self.efficientnet.learn(train_data)

    def get_features(self, x):
        x = self.forward(x)
        return x

    def get_loss(self, x, y):
        x = self.forward(x)
        loss = self.criteria[0](x, y)
        return loss

    def get_momentum_features(self, x):
        x = self.efficientnet.momentum_forward(x)
        return x

    def update_momentum(self, mu):
        self.efficientnet.update_momentum(mu)

    def get_regularization_loss(self):
        # L2 regularization
        reg_loss = 0.0
        for p in self.parameters():
            reg_loss += p.norm(2).sum()
        return reg_loss

    def get_total_params(self):
        return sum(p.numel() for p in self.parameters())

def supported_hyperparameters():
    return {'lr', 'momentum'}