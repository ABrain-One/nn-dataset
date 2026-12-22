import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion_factor):
        super().__init__()
        mid_channels = in_channels * expansion_factor
        self.expand_conv = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.norm1 = nn.BatchNorm2d(mid_channels)
        self.conv = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.norm2 = nn.BatchNorm2d(mid_channels)
        self.squeeze_excitation = nn.Conv2d(mid_channels, mid_channels // 16, kernel_size=1)
        self.excitation = nn.Conv2d(mid_channels // 16, mid_channels, kernel_size=1)
        self.project_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.norm3 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x

        out = self.expand_conv(x)
        out = self.norm1(out)
        out = nn.functional.relu(out)
        out = self.conv(out)
        out = self.norm2(out)
        out = nn.functional.relu(out)
        out = nn.functional.avg_pool2d(out, kernel_size=3, stride=1, padding=1)
        out = self.squeeze_excitation(out)
        out = nn.functional.relu(out)
        out = self.excitation(out)
        out = self.project_conv(out)
        out = self.norm3(out)
        out += self.shortcut(identity)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.conv_stem = nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn_stem = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.blocks = nn.Sequential(
            Block(64, 64, stride=1, expansion_factor=4),
            Block(64, 128, stride=2, expansion_factor=4),
            Block(128, 128, stride=1, expansion_factor=4),
            Block(128, 256, stride=2, expansion_factor=4),
            Block(256, 256, stride=1, expansion_factor=4),
            Block(256, 512, stride=2, expansion_factor=4),
            Block(512, 512, stride=1, expansion_factor=4)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)
        self.train_setup(prm)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.bn_stem(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x)
        x = self.blocks(x)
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