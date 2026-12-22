import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, input_channels, output_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride

        hidden_dim = int(input_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and input_channels == output_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(input_channels, hidden_dim, 1, 1, 0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, output_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(output_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class EfficientNetLiteBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(EfficientNetLiteBlock, self).__init__()
        self.inverted_residual = InvertedResidual(in_channels, out_channels, stride, expand_ratio=4)

    def forward(self, x):
        return self.inverted_residual(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            EfficientNetLiteBlock(32, 32, stride=1),
            EfficientNetLiteBlock(32, 32, stride=2),
            EfficientNetLiteBlock(32, 32, stride=2),
            EfficientNetLiteBlock(32, 64, stride=2)
        )
        self.block1 = EfficientNetLiteBlock(64, 64, stride=1)
        self.block2 = EfficientNetLiteBlock(64, 128, stride=2)
        self.block3 = nn.Sequential(
            EfficientNetLiteBlock(128, 128, stride=1),
            EfficientNetLiteBlock(128, 128, stride=1)
        )
        self.block4 = EfficientNetLiteBlock(128, 256, stride=2)
        self.block5 = nn.Sequential(
            EfficientNetLiteBlock(256, 256, stride=1),
            EfficientNetLiteBlock(256, 256, stride=1)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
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

# Implementation used in the training loop
# ----------------------------------------------------------------------------
# No prior or prior-network classes. (Other possible argument: PriorNetwork.)
# ----------------------------------------------------------------------------
# Target: minimize test_loss after train_setup.
# Hyperparameters (in prm): lr, momentum. (E.g. prm-keys: {'lr', 'momentum', 'dropout', 'weight_decay'}).
# Public API (must implement): def train_setup(self, prm) and def learn(self, train_data)
# Private helper (must use): self.device = ... (e.g., self.device = torch.device('cpu'))
# ----------------------------------------------------------------------------
# Hint: you might want to use the following math function to get the square root of the sum of the squares of a list of tensors:
# def l2_norm(t): return torch.norm(t, p=2, dim=1, keepdim=True).clamp(min=1e-12).expand_as(t)
# ----------------------------------------------------------------------------
# Note: Edge-friendly latency is more important than GPU efficiency (no hard-coded for-loops).
# Note: Please DO NOT use pretrained weights.
# Note: Your model must have an input shape that matches the training dataset (CIFAR-10 channels-first (3, 32, 32)).
# Note: The total number of parameters must be <= 500000 (e.g., class Net(nn.Module) must not exceed this total parameter count).
# ----------------------------------------------------------------------------