import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 64, 3, 1, 1),
            nn.MaxPool2d(2, 2)
        )
        self.layer1 = self._make_layer(64,  128, 2, 1)
        self.layer2 = self._make_layer(128, 256, 2, 1)
        self.layer3 = self._make_layer(256, 512, 2, 1)
        self.layer4 = self._make_layer(512, 512, 2, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride=stride))
        for _ in range(blocks - 1):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Template-required function to return the minimum set of hyperparameters:
def find_best_hyperparameters(hyper_dict, device, train_data, epochs):
    best_acc = 0.0
    best_hyper = {}
    for lr in hyper_dict['lr']:
        for momentum in hyper_dict['momentum']:
            # Clone and setup model (no need to handle duplicate names)
            model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={'lr': lr, 'momentum': momentum}, device=device).to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

            # Train/test setup (no dataloader; just run one epoch)
            train_data = list(train_data)
            model.train_setup({'lr': lr, 'momentum': momentum})
            for inputs, labels in train_data:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = nn.CrossEntropyLoss()(outputs, labels)
                loss.backward()
                optimizer.step()

            # Evaluate one epoch with the new parameters
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in train_data:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            # Check if current parameters yield best accuracy
            accuracy = 100 * correct / total
            if accuracy > best_acc:
                best_acc = accuracy
                best_hyper = {'lr': lr, 'momentum': momentum}
    return best_hyper