import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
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
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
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
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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
            self.optimizer.step()

def init_channels(in_channels):
    return int(in_channels)

def get_equivalent_channels(model: nn.Module, in_channels: int):
    return model(torch.zeros(1, in_channels, 32, 32)).shape[1]

def prune_channels(model: nn.Module, target_channels: int):
    def prune_layer(layer: nn.Module, target_channels: int):
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            if layer.out_features > target_channels:
                layer.out_features = target_channels
            if layer.in_features > target_channels:
                layer.in_features = target_channels
        elif isinstance(layer, (nn.BatchNorm2d, nn.GroupNorm)):
            layer.num_features = target_channels
        elif isinstance(layer, nn.Sequential):
            for sublayer in layer:
                prune_layer(sublayer, target_channels)
        else:
            raise ValueError(f"Unsupported layer type: {type(layer)}")

    prune_layer(model, target_channels)

def get_flops(model: nn.Module, input_size: tuple[int, int, int]):
    flops = 0
    for layer in model:
        if isinstance(layer, nn.Conv2d):
            flops += layer.in_channels * layer.out_channels * layer.kernel_size[0] * layer.kernel_size[1]
        elif isinstance(layer, nn.Linear):
            flops += layer.in_features * layer.out_features
    return flops

def train_setup(model: nn.Module, prm: dict):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def get_train_data(batch_size: int):
    import torchvision.transforms as T
    import torchvision.datasets as D
    transform = T.Compose([
        T.RandomResizedCrop(size=(32, 32), scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    train_data = D.CIFAR10(root='./data', train=True, download=True, transform=transform)
    train_data = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    return train_data

def make_model(in_shape: tuple[int, int, int, int], out_shape: tuple[int, int], prm: dict, edge_delay: bool):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_channels = init_channels(in_shape[1])
    target_params = 500000
    target_flops = 250000000  # 250M MACs
    edge_delay_budget = 200  # ms
    target_channels = 32
    max_channels = 128
    min_channels = 16
    max_layers = 20
    min_layers = 10

    model = Net(in_shape, out_shape, prm, device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_flops = get_flops(model, in_shape)

    if total_params > target_params or total_flops > target_flops:
        # Prune channels and layers to meet the parameter budget
        while total_params > target_params or total_flops > target_flops:
            prune_ratio = (total_params - target_params) / total_params if total_params > target_params else 0
            prune_flops = (total_flops - target_flops) / total_flops if total_flops > target_flops else 0
            prune_ratio = max(prune_ratio, prune_flops)
            if prune_ratio == 0:
                break
            new_channels = max(min_channels, int(target_channels * (1 - prune_ratio)))
            new_layers = max(min_layers, int(max_layers * (1 - prune_ratio)))
            model_size = get_equivalent_channels(model, new_channels)
            for layer in model.modules():
                if isinstance(layer, (nn.Conv2d, nn.Linear)):
                    layer.out_features = min(layer.out_features, model_size)
                    layer.in_features = min(layer.in_features, model_size)
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_flops = get_flops(model, in_shape)

    # Add edge-friendly latency-pen