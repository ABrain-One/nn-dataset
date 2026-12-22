import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)


class Net(nn.Module):

    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1)
        self.block1 = Block(64, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = Block(64, 128)
        self.dropout1 = nn.Dropout(p=prm.get('dropout', 0.3))
        self.block3 = Block(128, 128)
        self.block4 = Block(128, 256)
        self.block5 = Block(256, 256)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block6 = Block(256, 512)
        self.dropout2 = nn.Dropout(p=prm.get('dropout', 0.3))
        self.block7 = Block(512, 512)
        self.block8 = Block(512, 512)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

        self.optimizer = None
        self.criteria = None

    def supported_hyperparameters(self):
        return {'lr', 'momentum', 'weight_decay'}

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (
            nn.CrossEntropyLoss().to(self.device),
            nn.CrossEntropyLoss().to(self.device),
        )
        lr, momentum = prm['lr'], prm['momentum']
        self.optimizer = torch.optim.SGD(
            self.parameters(), lr=lr, momentum=momentum, weight_decay=prm.get('weight_decay', 0.0)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.block1(x)
        x = self.pool1(x)
        x = self.block2(x)
        x = self.dropout1(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.pool2(x)
        x = self.block6(x)
        x = self.dropout2(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()