import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Follow the new guidance
        self.num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_epoch(net, train_data):
    net.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(net.device), labels.to(net.device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        net.optimizer.step()

def validate_model(net, val_data):
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val__data:
            images, labels = images.to(net.device), labels.to(net.device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def learn(net, train_data, val_data, prm):
    best_acc = 0.0
    for epoch in range(25):  # loop over the dataset multiple times
        print(f'Epoch {epoch+1}/{25}')
        train_epoch(net, train_data)
        acc = validate_model(net, val_data)
        if acc > best_acc:
            best_acc = acc
            torch.save(net.state_dict(), 'best_model.pth')
        print(f'Validation Accuracy: {best_acc}')
    print('Finished Training')

def run(in_shape, out_shape, prm):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    net = Net(in_shape, out_shape, prm, device)
    total_params = net.count_params()
    assert total_params <= 500000, "Total parameters exceed limit."
    train_net, _ = train_setup(net, prm)
    learn(train_net, None, None, prm)
    return net.eval()