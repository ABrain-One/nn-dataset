import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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


def check_shape(prm):
    return [1, 3, 32, 32]

def get_train_data_loader(dataset, prm):
    return torch.utils.data.DataLoader(dataset, batch_size=prm['batch_size'], shuffle=True)

def get_val_data_loader(dataset, prm):
    return torch.utils.data.DataLoader(dataset, batch_size=prm['batch_size'], shuffle=False)

def get_test_data_loader(dataset, prm):
    return torch.utils.data.DataLoader(dataset, batch_size=prm['batch_size'], shuffle=False)

def get_train_data_loader(dataset, prm):
    return torch.utils.data.DataLoader(dataset, batch_size=prm['batch_size'], shuffle=True)

def get_test_data_loader(dataset, prm):
    return torch.utils.data.DataLoader(dataset, batch_size=prm['batch_size'], shuffle=False)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_setup(net, prm):
    device = get_device()
    net.train_setup(prm)
    return net, prm, device

def get_loss_fn():
    return nn.CrossEntropyLoss()

def get_optimizer(net, prm):
    return torch.optim.SGD(net.parameters(), lr=prm['lr'], momentum=prm['momentum'])

def train_epoch(net, train_loader, prm):
    net.train()
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(get_device()), labels.to(get_device())
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        net.optimizer.step()
    return net

def validate_model(net, val_loader):
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(get_device()), labels.to(get_device())
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def train(net, train_loader, val_loader, prm):
    best_acc = 0.0
    for epoch in range(prm['epochs']):
        net = train_epoch(net, train_loader, prm)
        acc = validate_model(net, val_loader)
        if acc > best_acc:
            best_acc = acc
            torch.save(net.state_dict(), 'best_model.pth')
        print(f'Epoch {epoch+1}, Accuracy: {acc*100:.2f}%')
    print('Finished Training')
    return net

def create_model(in_shape, out_shape, prm):
    device = get_device()
    net = Net(in_shape, out_shape, prm, device)
    prm = {
        'batch_size': 64,
        'epochs': 10,
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 5e-4
    }
    return train(net, get_train_data_loader(CIFAR10(root='.', train=True, download=True), prm),
                 get_val_data_loader(CIFAR10(root='.', train=False, download=True), prm), prm)