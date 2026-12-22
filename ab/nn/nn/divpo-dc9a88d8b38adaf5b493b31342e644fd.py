import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.dropout_prob = prm.get('dropout', 0.0)

        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_act = nn.ReLU(inplace=True)

        self.feature_extractor = nn.Sequential(
            Block(32, 64, 3, 1, 0.25),
            Block(64, 128, 3, 1, 0.25),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        self.classifier = nn.Linear(128 * 8 * 8, self.num_classes)
        if self.dropout_prob > 0.0:
            self.dropout = nn.Dropout(self.dropout_prob)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_act(x)
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1)
        if hasattr(self, 'dropout'):
            x = self.dropout(x)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dropout_prob):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size // 2)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout_prob) if dropout_prob > 0.0 else None
        self._init_weights()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

    def _init_weights(self):
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.bn.weight, 1)
        nn.init.constant_(self.bn.bias, 0)

    def forward(self, x):
        identity = x
        out = self.conv(x)
        out = self.bn(out)
        out = self.act(out)
        if self.drop is not None:
            out = self.drop(out)
        if self.stride != 1 or self.in_channels != self.out_channels:
            identity = nn.functional.avg_pool2d(identity, kernel_size=2, stride=2) if self.stride != 1 else identity
            identity = nn.functional.pad(identity, (0, 0, 0, 0, 0, self.out_channels - self.in_channels), "constant", 0)
        out += identity
        return out