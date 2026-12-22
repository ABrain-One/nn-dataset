import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Involution(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

    def forward(self, x):
        B, C, H, W = x.shape
        y = self.pool(x)
        y = self.conv(y)
        return x * y.sigmoid()

class InvolutionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.involution = Involution(dim)

    def forward(self, x):
        return self.involution(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.involution_block = InvolutionBlock(dim=self.in_channels)
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.maxpool = nn.MaxPool2d(2, 2)
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.involution_block2 = InvolutionBlock(dim=32)
        self.layer2 = self.make_layer(32, 64, 4, 2)
        self.involution_block3 = InvolutionBlock(dim=64)
        self.layer3 = self.make_layer(64, 128, 6, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, self.num_classes)

        self._init_weights()

    def make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int = 1) -> nn.Sequential:
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'] if 'lr' in prm else 0.1,
            momentum=prm['momentum'] if 'momentum' in prm else 0.9,
            weight_decay=0 if 'weight_decay' not in prm else prm['weight_decay'],
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.forward(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.involution_block(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.involution_block2(x)
        x = self.layer2(x)
        x = self.involution_block3(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class Block(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        if stride != 1 or in_planes != out_planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_planes)
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

    def get_memory_budget(self):
        return sum(p.numel() for p in self.parameters())

    def get_flops_budget(self, x):
        M, N, H, W = self.conv1.weight.shape
        if self.downsample is not None:
            _, _, h, w = x.shape
        else:
            h, w = H, W
        return 2 * N * H * W * h * w + 2 * N * h * w

    def update_parameters(self, prm: dict) -> None:
        if 'lr' in prm:
            for pg in self.parameters():
                pg.data.clamp_(-prm['lr'], prm['lr'])
        if 'weight_decay' in prm:
            for pg in self.parameters():
                pg.data.mul_(1 - prm['weight_decay'])
        if 'momentum' in prm:
            if self.bn1.momentum is None:
                self.bn1.momentum = prm['momentum']
            self.bn2.momentum = prm['momentum']