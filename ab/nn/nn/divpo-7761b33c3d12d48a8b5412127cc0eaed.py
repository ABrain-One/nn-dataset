import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape as per guidance
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 2, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        self._initialize_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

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
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def get_train_transform(size):
    return nn.Sequential(
        nn.Pad(padding=(2, 2, 2, 2)),
        nn.RandomResizedCrop(size=size, scale=(0.5, 1.0)),
        nn.RandomHorizontalFlip(),
        nn.RandomApply(nn.ColorJitter(0.4, 0.4, 0.4, 0.1), p=0.8),
        nn.RandomGrayscale(p=0.2),
        nn.ToDtype(dtype=torch.float32, scale=True, inplace=False)
    )

def get_test_transform():
    return nn.Sequential(
        nn.ToDtype(dtype=torch.float32, scale=True, inplace=False),
        nn.Resize(size=(32, 32))
    )

def get_data_loaders(prm):
    root_dir = './data/cifar-10'
    train_transform = get_train_transform(size=32)
    test_transform = get_test_transform()

    train_dataset = torchvision.datasets.CIFAR10(
        root=root_dir,
        train=True,
        download=True,
        transform=train_transform
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root=root_dir,
        train=False,
        download=True,
        transform=test_transform
    )

    batch_size = prm.get('batch_size', 64)
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    return train_loader, test_loader

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    train_data, _ = get_data_loaders(prm)
    model.train_setup(prm)
    return model, train_data

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_complexity_breakdown(model):
    flops = 0
    params = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            kernel_size = module.kernel_size[0] * module.kernel_size[1]
            input_channels = module.in_channels
            output_channels = module.out_channels
            padding = module.padding[0] if isinstance(module, nn.Conv2d) else 0
            flop_count = (kernel_size * input_channels * output_channels + output_channels) * (
                    (2 + padding) * (2 + padding) + 1)
            flop_count *= module.out_height * module.out_width
            flops += flop_count
            params += module.weight.numel()
            if module.bias is not None:
                params += module.bias.numel()

    total_params = params
    total_flops = flops
    layer_counts = {
        'Conv2d': len([m for m in model.modules() if isinstance(m, nn.Conv2d)]),
        'BatchNorm2d': len([m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]),
        'Linear': len([m for m in model.modules() if isinstance(m, nn.Linear)])
    }
    return total_params, total_