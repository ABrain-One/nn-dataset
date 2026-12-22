import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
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
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        return self.classifier(x)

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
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
            self.downsample = nn.Sequential()

    def forward(self, x):
        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out

def check_shape(prm):
    return in_shape

def get_train_data_loader(prm):
    batch_size = prm.get('batch_size', 64)
    # Placeholder for the training data loader. Replace with actual implementation.
    # return DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    return None

def train_setup(prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    train_data = get_train_data_loader(prm)
    model.train_setup(prm)
    return model, device, train_data

def train(model, device, train_data, optimizer):
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3)
        optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def evaluate(model, device, eval_data):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in eval_data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def objective(prm):
    in_shape = (3, 32, 32)
    out_shape = (10,)
    model, device, train_data = train_setup(prm)
    optimizer = model.optimizer
    for epoch in range(1, 26):
        train(model, device, train_data, optimizer)
        if epoch % 5 == 0:
            with torch.no_grad():
                eval_data = torch.utils.data.DataLoader(
                    torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                                 transform=torchvision.transforms.ToTensor()),
                    batch_size=64, shuffle=False
                )
                accuracy = evaluate(model, device, eval_data)
            print(f'Epoch {epoch}, Validation Accuracy: {accuracy:.4f}')
    return count_params(model)

def prune_model(model):
    pruned_model = nn.Sequential()
    for name, module in model.named_children():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if module.weight.abs().sum().item() == 0:
                continue

            if isinstance(module, nn.Linear):
                module = module.to_dense()

            pruned_channels = module.weight.abs().sum(dim=(1, 2, 3)) < 1e-6
            if pruned_channels.all():
                continue

            pruned_module = type(module)(
                in_features=module.in_features,
                out_features=module.out_features,
                bias=module.bias is not None
            )
            pruned_module.weight.data = module.weight.data[~pruned_channels]

            if module.bias is not None:
                pruned_module.bias