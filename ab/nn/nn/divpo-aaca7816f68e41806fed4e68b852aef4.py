import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SimpleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(SimpleBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.dropout_rate = prm.get('dropout', 0.0)
        
        self.stem = SimpleBlock(self.in_channels, 32)
        self.stage1 = self._make_stage(32, 64, 6, 3)
        self.stage2 = self._make_stage(64, 128, 3, 2)
        self.stage3 = self._make_stage(128, 256, 3, 2)
        self.classifier = nn.Linear(256, self.num_classes)
        if self.dropout_rate > 0:
            self.dropout = nn.Dropout(self.dropout_rate)

    def _make_stage(self, in_channels, out_channels, blocks, stride):
        stage = []
        stage.append(nn.MaxPool2d(stride)) if stride > 1 else None
        stage.append(SimpleBlock(in_channels, out_channels))
        for _ in range(blocks - 1):
            stage.append(SimpleBlock(out_channels, out_channels))
        return nn.Sequential(*stage)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = nn.AdaptiveAvgPool2d((1, 1))(x)
        x = x.view(x.size(0), -1)
        if hasattr(self, 'dropout'):
            x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()