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
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(Block(32, 32, 3, 1, 1, 1, 1), Block(32, 32, 3, 1, 1, 1, 1))
            # ... repeat Block patterns above ...

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )
        self._initialize_weights()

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
            weight_decay=0.0001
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

    class Block(nn.Module):
        def __init__(self, in_channels, out_channels, kernel_size, stride, pad, exp_size, se_ratio):
            super().__init__()
            self.conv1 = nn.Conv2d(in_channels, exp_size, kernel_size, stride, pad, groups=exp_size, bias=False)
            self.bn1 = nn.BatchNorm2d(exp_size)
            self.act1 = nn.ReLU(inplace=True)
            self.se = SEModule(exp_size, se_ratio)
            self.conv2 = nn.Conv2d(exp_size, out_channels, kernel_size=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.shortcut = nn.Sequential()
            if stride == 1 and in_channels != out_channels:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels)
                )

        def forward(self, x):
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.act1(out)
            out = self.se(out)
            out = self.conv2(out)
            out = self.bn2(out)
            out = out + self.shortcut(x)
            out = self.act1(out)
            return out

        class SEModule(nn.Module):
            def __init__(self, channel, ratio):
                super(SEModule, self).__init__()
                self.avg_pool = nn.AdaptiveAvgPool2d(1)
                self.fc = nn.Sequential(
                    nn.Linear(channel, channel // ratio, bias=False),
                    nn.ReLU(inplace=True),
                    nn.Linear(channel // ratio, channel, bias=False),
                    nn.Sigmoid()
                )

            def forward(self, x):
                b, c, _, _ = x.size()
                y = self.avg_pool(x).view(b, c)
                y = self.fc(y).view(b, c, 1, 1)
                return x * y

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

# Example of Block usage (for structure completeness):
# self.layers = nn.Sequential(
#     Net.Block(32, 32, 3, 1, 1, 1, 1),
#     Net.Block(32, 32, 3, 1, 1, 1, 1),
#     ... repeat Block patterns above ...
#     nn.AdaptiveAvgPool2d((6, 6)),
#     nn.Flatten(),
#     nn.Linear(32 * 6 * 6, 512),
#     nn.ReLU(inplace=True),
#     nn.Dropout(p=prm.get('dropout', 0.4)),
#     nn.Linear(512, num_classes)
# )