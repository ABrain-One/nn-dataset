import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, expansion_ratio, stride=1):
        super().__init__()
        self.expansion = expansion_ratio
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

        self.hidden_channels = in_channels * expansion_ratio
        self.use_res_connection = self.stride == 1 and in_channels == out_channels

        self.conv1 = nn.Conv2d(in_channels, self.hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.hidden_channels)
        self.conv2 = nn.Conv2d(self.hidden_channels, self.hidden_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(self.hidden_channels)
        self.conv3 = nn.Conv2d(self.hidden_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.dropout = nn.Dropout(p=0.2, inplace=True)

    def forward(self, x):
        shortcut = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.dropout(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.use_res_connection:
            out += shortcut

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (batch, channels, height, width) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes

        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(32)
        self.dropout = nn.Dropout(p=0.2, inplace=True)

        self.feature_extractor = nn.Sequential(
            Block(32, 64, expansion_ratio=2, stride=1),
            Block(64, 64, expansion_ratio=2, stride=1),
            Block(64, 128, expansion_ratio=2, stride=2),
            Block(128, 128, expansion_ratio=2, stride=1),
            Block(128, 256, expansion_ratio=2, stride=2),
            Block(256, 256, expansion_ratio=2, stride=1),
        )

        self.classifier = nn.Linear(256 * 8 * 8, num_classes)

        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = self.dropout(x)
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((8, 8))(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        # Already done in __init__
        pass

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