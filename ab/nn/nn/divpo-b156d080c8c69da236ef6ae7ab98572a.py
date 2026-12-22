import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(32, 64, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
        )
        self.layer1 = nn.Sequential(Block(64, 64, kernel_size=3, padding=1))
        self.layer2 = nn.Sequential(
            Block(64, 128, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
        )
        self.layer3 = nn.Sequential(
            Block(128, 128, kernel_size=3, padding=1),
            Block(128, 128, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
        )
        self.layer4 = nn.Sequential(Block(128, 256, kernel_size=3, padding=1))
        self.layer5 = nn.Sequential(Block(256, 256, kernel_size=3, padding=1))
        self.layer6 = nn.Sequential(
            Block(256, 512, kernel_size=3, padding=1),
            Block(512, 512, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.final_conv = nn.Conv2d(512, num_classes, kernel_size=1)

        momentum = prm.get('momentum', 0.9)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        self.stem.to(self.device)
        self.layer1.to(self.device)
        self.layer2.to(self.device)
        self.layer3.to(self.device)
        self.layer4.to(self.device)
        self.layer5.to(self.device)
        self.layer6.to(self.device)
        self.final_conv.to(self.device)

        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=momentum,
            weight_decay=prm.get('weight_decay', 0),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.final_conv(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return x

    def train_setup(self, prm):
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0),
        )

    def learn(self, data: torch.utils.data.DataLoader):
        self.train()
        for inputs, labels in data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()