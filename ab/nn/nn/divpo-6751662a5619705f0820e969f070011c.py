import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(image_size):
    return (3, image_size, image_size)

def count_params(net):
    return sum(p.numel() for p in net.parameters())

def get_best_channels(experiments):
    best_channels = None
    best_error = 1.0
    for result in experiments:
        in_shape = result['in_shape']
        error = result['error']
        if error < best_error:
            best_channels = (in_shape[1] if len(in_shape) == 4 else in_shape[0],)
            best_error = error
    return best_channels

def evaluate(net, val_data):
    device = next(net.parameters()).device
    net.eval()
    total_correct = 0
    total_examples = 0
    with torch.no_grad():
        for inputs, labels in val_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total_correct += (predicted == labels).sum().item()
            total_examples += labels.size(0)
    error_rate = 1 - total_correct / total_examples
    return error_rate

def train_model(net, train_data, val_data, prm):
    net, device = train_setup(net, prm)
    best_error = 1.0
    for epoch in range(prm.get('epochs', 1)):
        net.learn(train_data)
        error_rate = evaluate(net, val_data)
        if error_rate < best_error:
            best_error = error_rate
            torch.save(net.state_dict(), 'best_model.pth')
        print(f'Epoch {epoch+1}, Error: {error_rate:.4f}, Best Error: {best_error:.4f}')
    return net

def design_model(in_shape, out_shape, prm):
    prm = {**prm, 'epochs': 1}
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    if in_channels == 3:  # Use 3 for CIFAR-10
        best_channels = (3,)
    else:
        best_channels = get_best_channels([
            {'in_shape': (3, 32, 32), 'error': 0.0},
            {'in_shape': (32, 32, 32), 'error': 0.1},
            {'in_shape': (64, 16, 16), 'error': 0.2}
        ])
    net = Net(in_channels, best_channels, prm, device='cpu')
    total_params = count_params(net)
    assert total_params <= 500000, f'Total parameters: {total_params}'
    return net

def create_datasets(dataset_path):
    from torchvision import datasets, transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    train_set = datasets.CIFAR10(dataset_path, train=True, download=True, transform=transform)
    val_set = datasets.CIFAR10(dataset_path, train=False, download=True, transform=transform)
    return train_set, val_set

def main():
    prm = {'lr': 0.01, 'momentum': 0.9}
    dataset_path = './data'
    in_shape = get_input_shape((32, 32))
    out_shape = (10, 1)
    train_data, val_data = create_datasets(dataset_path)
    train_data = torch.utils.data.DataLoader(train_data, batch_size=128, shuffle=True, num_workers=2)
    val_data = torch.utils.data.DataLoader(val_data, batch_size=128, shuffle=False, num_workers=2)
    net = design_model(in_shape, out_shape, prm)
    train_model(net, train_data, val_data, prm)

if __name__ == '__main__':
    main()