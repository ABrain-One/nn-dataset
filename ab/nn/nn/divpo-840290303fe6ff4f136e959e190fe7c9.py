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
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device
    return net.to(device)

def get_input_shape(in_channels, height, width):
    return (in_channels, height, width)

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def train_dataset(net, prm):
    from torchvision import datasets, transforms
    root_dir = '/tmp/cifar10-train'
    in_channels, height, width = get_input_shape(3, 32, 32)
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(height, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    dataset = datasets.CIFAR10(root_dir, train=True, download=True, transform=transform)
    return torch.utils.data.DataLoader(dataset, batch_size=prm.get('batch_size', 64), shuffle=True)

def evaluate(net, prm):
    import time
    net.eval()
    in_channels, height, width = get_input_shape(3, 32, 32)
    train_data = train_dataset(net, prm)
    correct = 0
    total = 0
    start_time = time.time()
    with torch.no_grad():
        for images, labels in train_data:
            images = images.to(net.device)
            labels = labels.to(net.device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    elapsed_time = time.time() - start_time
    print(f'Accuracy: {100 * correct / total}%, Time: {elapsed_time}s')
    return correct / total, elapsed_time

def train(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_data = train_dataset(net, prm)
    net = train_setup(net, prm)
    for epoch in range(prm.get('epochs', 10)):
        net.learn(train_data)
        acc, _ = evaluate(net, prm)
        print(f'Epoch [{epoch + 1}/{prm.get("epochs", 10)}], Accuracy: {acc}%')
    return net

def model(in_shape, out_shape, prm):
    in_channels, _, _ = in_shape
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    try:
        prm['batch_size'] = 64
        prm['epochs'] = 3
        prm['lr'] = 0.01
        prm['momentum'] = 0.9
        total_params = count_params(net)
        target_params = prm.get('weight_decay', 0.0) > 0.0
        if target_params:
            prm['lr'] = 0.001
        train(net, prm)
        final_params = count_params(net)
        if target_params and final_params > total_params:
            prm['weight_decay'] = 0.0005
            train(net, prm)
    except Exception as e:
        import traceback
        print(traceback.format_exc())
    return net