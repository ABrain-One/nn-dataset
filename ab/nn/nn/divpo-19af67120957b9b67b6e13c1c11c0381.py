import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Depthwise Conv -> ConvBlock -> SqueezeExcite -> Pointwise Conv """

    def __init__(self, in_channels, out_channels, stride, expand_ratio, se_ratio=0.25):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        squeeze_channels = int(in_channels * se_ratio)

        self.conv = nn.Sequential(
            # Depthwise
            nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(),

            # Pointwise
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),

            # Squeeze & Excitation
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim, squeeze_channels, 1, 1, 0),
            nn.SiLU(),
            nn.Conv2d(squeeze_channels, hidden_dim, 1, 1, 0),
            nn.Sigmoid(),

            # Pointwise
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        return x + self.conv(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),

            # EfficientViT blocks
            Block(32, 32, 1, 4),
            Block(32, 32, 1, 4),
            Block(32, 32, 1, 4),

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def forward(self, x):
        return self.model(x)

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