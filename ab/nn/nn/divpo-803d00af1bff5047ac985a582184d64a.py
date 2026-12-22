import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=3, n=3, r=16, s=1
            # e.g. InvertedResidual(32, 32, 16, 1, [1, 1, 1]),
            #      InvertedResidual(32, 32, 16, 1, [1, 1, 1]),
            #      InvertedResidual(32, 32, 16, 1, [1, 1, 1])
            # Linear layer
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 500),
            nn.ReLU(inplace=True),
            # Final classifier
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(500, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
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
            self.optimizer.step()

# Optional: define InvertedResidual block if not used above
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, expansion, stride, block_config):
        super().__init__()
        self.use_res = stride == 1 and in_channels == out_channels
        out = int(out_channels * expansion)
        layers = []
        # Pointwise convolution for expansion
        if expansion != 1:
            layers.append(nn.Conv2d(in_channels, out, kernel_size=1, stride=1, bias=False))
            layers.append(nn.BatchNorm2d(out))
            layers.append(nn.ReLU6(inplace=True))
        # Depthwise convolution
        layers.append(nn.Conv2d(out, out, kernel_size=3, stride=stride, padding=1, groups=out, bias=False))
        layers.append(nn.BatchNorm2d(out))
        layers.append(nn.ReLU6(inplace=True))
        # Linear pointwise convolution
        layers.append(nn.Conv2d(out, out_channels, kernel_size=1, stride=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        # Skip connection
        if not self.use_res:
            layers.append(nn.Sequential(*[
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            ]))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res:
            return x + self.block(x)
        else:
            return self.block(x)