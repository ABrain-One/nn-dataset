import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        self.stride = stride
        self.expansion = expansion

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)

        if stride != 1 or in_channels != out_channels * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.act(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.in_channels = in_channels
        self.dropout = prm.get('dropout', 0.0)
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout),
            nn.Linear(128 * 6 * 6, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def check_shape(prm):
    return [1, in_channels, 32, 32]  # (B, C, H, W) for CIFAR-10

def get_train_data_loader(dataset, prm):
    return torch.utils.data.DataLoader(dataset, batch_size=prm['batch_size'], shuffle=True, num_workers=4)

def train(net, train_data, prm):
    net.train_setup(prm)
    for epoch in range(prm['epochs']):
        net.learn(train_data)
        correct = 0
        total = 0
        for images, labels in train_data:
            images, labels = images.to(net.device), labels.to(net.device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        print(f'Epoch {epoch+1}/{prm["epochs"]} - Accuracy: {100 * correct / total}%')
    return net

def generate_unique_name():
    return 'edge_efficient_shrunk_conv3_32_in3_blocks'

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def run_and_train(in_shape, out_shape, prm):
    device = get_device()
    name = generate_unique_name()
    prm['epochs'] = 10
    prm['batch_size'] = 32
    out_channels = prm['out_channels'] = 32
    in_channels = in_shape[1]
    exp_ratio = 1
    blocks = []

    while ((32 * exp_ratio) + sum(blocks) <= out_channels) and len(blocks) < 5:
        blocks.append(int(32 * exp_ratio))
        exp_ratio *= 1.5

    blocks = [int(32 * (2 ** (i / 2))) for i in range(len(blocks))]

    net_params = {
        'in_channels': in_channels,
        'out_channels': sum(blocks),
        'num_classes': out_shape[0],
        'blocks': blocks
    }

    net = Net(in_shape, out_shape, prm, device)
    prm['in_channels'] = in_channels
    prm['out_channels'] = sum(blocks)
    prm['num_classes'] = out_shape[0]

    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                                 transform=torchvision.transforms.ToTensor())
    train_data_loader = get_train_data_loader(train_dataset, prm)

    final_model = train(net, train_data_loader, prm)
    torch.save(final_model.state_dict(), f'{name}.pth')
    return net_params, name, prm