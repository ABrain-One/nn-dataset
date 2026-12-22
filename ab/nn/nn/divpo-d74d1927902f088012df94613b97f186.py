import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, expansion, stride=1):
        super().__init__()
        self.expansion = expansion
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = nn.AdaptiveAvgPool2d(1)  # Squeeze-and-excitation
        self.se_conv1 = nn.Conv2d(out_channels, out_channels // 8, kernel_size=1)
        self.se_conv2 = nn.Conv2d(out_channels // 8, out_channels, kernel_size=1)
        self.se_sigmoid = nn.Sigmoid()
        self.stride = stride
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False) if in_channels != out_channels or stride != 1 else None

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        se = self.se(out)
        se = self.se_conv1(se)
        se = self.relu(se)
        se = self.se_conv2(se)
        se = self.se_sigmoid(se)
        out = out * se
        if self.stride != 1 or self.proj is not None:
            identity = self.proj(x) if self.proj is not None else x
            identity = nn.functional.avg_pool2d(identity, kernel_size=self.stride, stride=self.stride)
        out += identity
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (batch, channels, height, width) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.in_channels = 64
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.feature_extractor = nn.Sequential(
            Block(64, 64, expansion=1, stride=1),
            Block(64, 128, expansion=2, stride=2),
            Block(128, 256, expansion=2, stride=2),
            Block(256, 512, expansion=2, stride=2)
        )
        self.classifier = nn.Linear(512 * 8 * 8, num_classes)
        # Use prm.get('dropout', 0.0) or prm.get('weight_decay', 0.0) ONLY if you also list them in supported_hyperparameters

    def forward(self, x):
        x = self.stem(x)
        x = self.maxpool(x)
        x = self.feature_extractor(x)
        x = nn.functional.adaptive_avg_pool2d(x, (8, 8))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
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