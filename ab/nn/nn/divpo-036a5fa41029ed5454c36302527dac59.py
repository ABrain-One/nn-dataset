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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(in_shape, prm):
    # Run a dummy forward pass to find the best channels for the first layer
    in_channels = in_shape[1]
    dummy_input = torch.randn(1, in_channels, 32, 32)
    model = Net(in_shape, out_shape=(1,), prm=prm, device='cpu')
    model.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
    model.to('cpu')
    model.eval()
    with torch.no_grad():
        try:
            _ = model(dummy_input)
        except Exception as e:
            print(f"Error with {in_channels} channels: {e}")
            return None

    # Get the maximum number of channels that does not exceed the parameter limit
    max_channels = 32
    for channels in range(max_channels, 0, -1):
        model = Net(in_shape, out_shape=(1,), prm=prm, device='cpu')
        model.conv1 = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
        model.to('cpu')
        model.eval()
        params = count_params(model)
        if params <= 500000:
            return channels

    return None  # No valid channel configuration found

def adjust_learning_rate(optimizer, epoch, prm):
    """Decay the learning rate with half-period of 2.5"""
    lr = prm['lr']
    if epoch >= 30:
        lr *= 0.1
    if epoch >= 60:
        lr *= 0.1
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def train_val_split(dataset):
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    return train_dataset, val_dataset

def train_model(dataset, prm, device):
    in_shape = (3, 32, 32)
    out_shape = (10,)
    best_acc1 = 0.0

    train_dataset, val_dataset = train_val_split(dataset)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=prm['batch_size'], shuffle=True, num_workers=2)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=prm['batch_size'], shuffle=False, num_workers=2)

    net = Net(in_shape, out_shape, prm, device)
    optimizer = torch.optim.SGD(net.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=prm['epochs'])

    for epoch in range(prm['epochs']):
        adjust_learning_rate(optimizer, epoch, prm)
        net.train_setup(prm)
        net.learn(train_loader)
        correct1 = 0.0
        total = 0
        with torch.no_grad():
            for n, (inputs, targets) in enumerate(val_loader):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = net(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct1 += predicted.eq(targets).sum().item()
        acc1 = correct1 / total
        if acc1 > best_acc1:
            best_acc1 = acc1
        print(f'Epoch {epoch+1}/{prm["epochs"]} - Acc@1 {acc1:.3f} ({best_acc1:.3f})')
        scheduler.step()

    return net

def main():
    prm = {
        'batch_size': 128,
        'epochs': 100,
        'lr': 0.1,
        'momentum': 0.9,
        'dropout': 0.3,
        'weight_decay': 5e-4
    }
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor())
    net = train_model(dataset, prm, device)
    best_channels = get_best_channels((3, 32, 32), prm)
    if best_channels is not None:
        print(f"Best channels: {best_channels}")

    # Dummy forward pass to export the architecture
    dummy_input = torch.randn(1, 3, 32, 32)
    traceable_model = torch.jit.trace(net, dummy_input)
    print(traceable_model)

if __name__ == '__main__':
    main()