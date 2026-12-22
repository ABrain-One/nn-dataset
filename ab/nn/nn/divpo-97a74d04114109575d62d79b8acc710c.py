import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. block(in_channels, mid_channels, 3, 1, 1)
            # ... (fill with 5-3 conv+bn+act blocks, params <= 500000)
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            # Dropout (if prm['dropout'] > 0):
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(4096, num_classes)
        )
        for layer in self.stem:
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, 0, 0.01)
                nn.init.constant_(layer.bias, 0)

        # Example of a block (invert residual block):
        class Block(nn.Module):
            def __init__(self, in_channels, mid_channels, kernel_size, stride, padding):
                super().__init__()
                self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size, stride, padding, bias=False)
                self.bn1 = nn.BatchNorm2d(mid_channels)
                self.act = nn.ReLU(inplace=True)
                self.conv2 = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False)
                self.bn2 = nn.BatchNorm2d(in_channels)
                self.resid = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=stride, bias=False),
                                           nn.BatchNorm2d(in_channels))

            def forward(self, x):
                residual = x
                out = self.conv1(x)
                out = self.bn1(out)
                out = self.act(out)
                out = self.conv2(out)
                out = self.bn2(out)
                residual = self.resid(residual)
                out += residual
                out = self.act(out)
                return out

        # Actual layer arrangement (fill this in with the above block and parameters):
        self.stem_and_layers = nn.Sequential(
            self.stem,
            # Block(in_channels, mid_channels, kernel_size, stride, padding) x N
            # ... (total params <= 500000)
            self.layers
        )

    def forward(self, x):
        x = self.stem_and_layers(x)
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
            self.optimizer.step()