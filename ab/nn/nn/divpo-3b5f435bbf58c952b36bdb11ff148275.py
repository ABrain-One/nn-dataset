import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        hidden_dim = int(out_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_channels)
        self.skip = (in_channels == out_channels) and (stride == 1)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.se is not None:
            out = self.se(out)
        if self.skip:
            out = out + x
        return self.relu(out)

    def fuse(self):
        if isinstance(self.conv1, nn.Conv2d) and isinstance(self.bn1, (nn.BatchNorm2d, nn.GroupNorm)):
            fused = getattr(torch.nn.quantized, f'{self.conv1.original_name}_activation')(
                self.conv1.weight, self.conv1.bias, self.bn1.weight, self.bn1.bias,
                self.bn1.eps, torch.nn.quantized.FloatFunctional.relu_fn
            )
            self.conv1 = fused
            del self.bn1, self.relu
        if isinstance(self.conv2, nn.Conv2d) and isinstance(self.bn2, (nn.BatchNorm2d, nn.GroupNorm)):
            fused = getattr(torch.nn.quantized, f'{self.conv2.original_name}_activation')(
                self.conv2.weight, self.conv2.bias, self.bn2.weight, self.bn2.bias,
                self.bn2.eps, torch.nn.quantized.FloatFunctional.relu_fn
            )
            self.conv2 = fused
            del self.bn2, self.relu
        if isinstance(self.conv3, nn.Conv2d) and isinstance(self.bn3, (nn.BatchNorm2d, nn.GroupNorm)):
            fused = getattr(torch.nn.quantized, f'{self.conv3.original_name}_activation')(
                self.conv3.weight, self.conv3.bias, self.bn3.weight, self.bn3.bias,
                self.bn3.eps, torch.nn.quantized.FloatFunctional.relu_fn
            )
            self.conv3 = fused
            del self.bn3, self.relu
        if isinstance(self.se, SEBlock):
            self.se.fuse()

class SEBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch, ch // 16, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(ch // 16, ch, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.avg_pool(x)
        y = y.view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, expansion=1)
        self.layer2 = Block(32, 32, expansion=1)
        self.layer3 = nn.Sequential(
            Block(32, 64, stride=1),
            Block(64, 64, stride=1)
        )
        self.layer4 = nn.Sequential(
            Block(64, 128, stride=1),
            Block(128, 128, stride=1)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()