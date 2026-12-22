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
            # d=3, n=3, s=1, r=16, m=2.5
            # e.g. InvertedResidual(32, 32, 3, 1, 16, 2.5)
            # ... (complete list of blocks)

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )
        for layer in self.stem:
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, 0, 0.01)
                nn.init.constant_(layer.bias, 0)

        self.classifier = self.layers

    def forward(self, x):
        x = self.stem(x)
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
            self.optimizer.step()

# Edge-friendly inverted residual block (to be repeated)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expansion, out_stage_multiplier):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        ew = in_channels * expansion
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, ew, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ew),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(ew, ew, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, groups=ew, bias=False),
            nn.BatchNorm2d(ew),
            # pw-linear
            nn.Conv2d(ew, out_channels * out_stage_multiplier, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels * out_stage_multiplier),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)