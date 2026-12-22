import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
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

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Block class (for example, using pre-defined ResBlock)
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


def check_shape(prm):
    return None

def get_train_data_loader(prm):
    batch_size = prm.get('batch_size', 64)
    transform_train = nn.Sequential(
        nn.Upsample((32, 32), mode='bilinear', align_corners=True),
        nn.Pad(2),
        nn.RandomErasing(p=0.25),
        nn.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    )
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    return torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_edge_model(in_shape, out_shape, prm):
    edge_budget_mb = prm.get('edge_budget', 0.5)
    device = torch.device('cpu')
    max_params = int(500000 * edge_budget_mb / 1e6)
    print(f'Edge-constrained training budget: {edge_budget_mb} MB ({max_params} total params)')

    all_models = []
    for _ in range(4):  # Run loop a few times to find a good model size
        model = None
        while model is None or count_params(model) > max_params:
            model = Net(in_shape, out_shape, prm, device)
            print(f'Attempted model size: {count_params(model):,}')

            if model is not None:
                all_models.append(model)

                # Prune the list to keep under the total parameter limit
                total_params = sum(count_params(m) for m in all_models)
                while total_params > max_params:
                    remove_idx = int(len(all_models) * total_params / max_params)
                    removed_model = all_models.pop(remove_idx)
                    total_params -= count_params(removed_model)
                    print(f'Removed {count_params(removed_model):,} params. New total: {total_params:,}')

        print(f'Final model size: {count_params(model):,}')
        return model

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def learn(model, prm, train_data):
    model, device = train_setup(model, prm)
    model.learn(train_data)
    return model

def run():
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'batch_size': 128,
        'edge_budget': 0.5,
    }
    in_shape = (3, 32, 32)  # channels-first C x H x W
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    train_data = get_train_data