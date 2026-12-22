import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv1(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.conv1 = Block(self.in_channels, 64, stride=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = Block(64, 128, stride=1)
        self.conv3 = Block(128, 256, stride=1)
        self.conv4 = Block(256, 512, stride=1)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        self.fc1 = nn.Linear(512 * 4 * 4, 1024)
        self.fc2 = nn.Linear(1024, 10)

        self._build(in_shape, out_shape)

    def _build(self, in_shape, out_shape):
        self.features = nn.Sequential(
            self.conv1,
            self.pool,
            self.conv2,
            self.pool,
            self.conv3,
            self.pool,
            self.conv4,
            self.pool,
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            self.dropout,
            self.fc1,
            nn.ReLU(inplace=True),
            self.dropout,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            self.fc2,
        )

        self.to(self.device)

        num_classes = int(out_shape[0])
        for layer in self.features:
            if isinstance(layer, nn.Linear):
                layer.out_features = self.fc1.in_features
        self.fc1.out_features = self.fc2.in_features = self.features[0].out_channels = self.features[3].out_channels = self.features[6].out_channels = self.features[9].out_channels = self.features[11].out_channels = self.features[13].out_channels = self.fc1.in_features
        self.fc2.in_features = self.fc2.out_features = num_classes

    def forward(self, x):
        x = self.features(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()