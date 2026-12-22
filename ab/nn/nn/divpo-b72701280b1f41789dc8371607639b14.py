import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(input_size, prm, device):
    layer_channels = [32, 64, 128]
    model = Net(in_shape=input_size, out_shape=(10,), prm=prm, device=device)
    model.to(device)
    return max(layer_channels, key=lambda x: count_params(model) <= 500000)

def train_schdule(epoch_size, prm):
    lr_schdule = [
        (0, 0.01),
        (epoch_size * 0.25, 0.002),
        (epoch_size * 0.5, 0.0004),
        (epoch_size, 0.00004)
    ]
    return [
        (epoch_size * i // 100, lr)
        for i, lr in lr_schdule
    ] + [(None, 0.00004)]

def learn(net, train_data, device, prm):
    epoch_size = prm.get('epoch_size', 10)
    lr_schdule = train_schdule(epoch_size, prm)
    best_acc = 0

    for epoch in range(epoch_size):
        net.train_setup(prm)
        epoch_lr = None
        for param_group in net.optimizer.param_groups:
            epoch_lr = param_group['lr']
            param_group['lr'] = next(x[1] for x in lr_schdule if x[0] is None or x[0] <= epoch)

        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            net.optimizer.zero_grad()
            outputs = net(inputs)
            loss = net.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3)
            net.optimizer.step()

        if epoch % 3 == 0:
            net.eval()
            with torch.no_grad():
                correct = 0
                total = 0
                for val_inputs, val_labels in train_data:
                    val_inputs, val_labels = val_inputs.to(device), val_labels.to(device)
                    val_outputs = net(val_inputs)
                    _, predicted = torch.max(val_outputs.data, 1)
                    total += val_labels.size(0)
                    correct += (predicted == val_labels).sum().item()
            accuracy = 100 * correct / total
            print(f'Epoch [{epoch + 1}/{epoch_size}], Learning Rate: {epoch_lr}, Validation Accuracy: {accuracy:.2f}%')

            if accuracy > best_acc:
                best_acc = accuracy
                torch.save(net.state_dict(), 'best_model.pth')

    print('Finished Training')

def run():
    prm = {
        'epoch_size': 10,
        'lr': 0.01,
        'momentum': 0.9,
        'dropout': 0.0
    }
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_size = (3, 32, 32)
    best_channels = get_best_channels(input_size, prm, device)
    print(f'Best channels: {best_channels}')

    in_shape = (3, 32, 32) if len(in_shape) == 4 else (32 * 32 * 3, 32, 32)
    out_shape = (10,)
    net = Net(in_shape, out_shape, prm, device)
    assert count_params(net) <= 500000

    train_data = torch.utils.data.DataLoader(
        torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor()),
        batch_size=32, shuffle=True
    )
    learn(net, train_data, device, prm)

if __name__ == '__main__':
    run()