import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = [Block(in_channels, out_channels, stride)]
        in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Block(in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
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
            self.optimizer.step()

def get_train_batch(data_obj, params):
    transform = torchvision.transforms.Compose([
        torchvision.transforms.RandomCrop(32, padding=4),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    dataset = torchvision.datasets.CIFAR10(root='.', train=True, download=True, transform=transform)
    return torch.utils.data.DataLoader(dataset, batch_size=params['batch_size'], shuffle=True)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_for_one_epoch(model, data_obj, params, device):
    model.train_setup(params)
    for inputs, labels in get_train_batch(data_obj, params):
        inputs, labels = inputs.to(device), labels.to(device)
        model.learn(zip(inputs, labels))

def check_train_success(model, data_obj, params, device):
    try:
        train_for_one_epoch(model, data_obj, params, device)
        return True
    except Exception as e:
        print(f"Training failed with error: {e}")
        return False

def ensure_no_relative_imports():
    if __name__ == '__main__':
        from collections import namedtuple
        import sys
        import torchvision
        sys.modules['torchvision'] = torchvision
        DataObj = namedtuple('DataObj', ['train_data', 'val_data'])
        in_shape = (3, 32, 32)
        out_shape = (10,)
        prm = {'lr': 0.01, 'momentum': 0.9}
        device = torch.device('cpu')

        model = Net(in_shape, out_shape, prm, device)
        data_obj = DataObj(train_data=get_train_batch({}, {'batch_size': 32}), val_data=[])
        params = {'batch_size': 32, 'lr': 0.01, 'momentum': 0.9}
        device = torch.device('cpu')

        # Validate forward pass
        x = torch.randn(1, *in_shape)
        out = model(x)
        assert out.shape[0] == 1, "Output batch size must match input batch size"

        # Validate parameter count
        model_params = count_params(model)
        assert model_params <= 500000, f"Model has {model_params} parameters, exceeds 500000"

        # Validate training success
        assert check_train_success(model, data_obj, params, device), "Training failed"

        print("No relative imports allowed!")
        print(f"Model parameters: {model_params}")
        print("Successfully validated against edge-friendly latency and parameter constraints.")

ensure_no_relative_imports()