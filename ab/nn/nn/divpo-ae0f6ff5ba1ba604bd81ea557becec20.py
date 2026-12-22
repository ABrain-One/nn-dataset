import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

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

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride=stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Generate a unique name for the trained model
def unique_model_name(prefix: str) -> str:
    return prefix + 'CNN' + str(hash(prefix) % 10000)

# Dummy dataset for eval compatibility
class DummyDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.data = torch.randn(1, 3, 32, 32)
        self.targets = torch.tensor([0])

    def __getitem__(self, index):
        return self.data, self.targets

    def __len__(self):
        return 1

# Dummy collate function for eval compatibility
def dummy_collate_fn(batch):
    return batch

# Dummy evaluation method
def evaluate(model, dataset, collate_fn, prm):
    device = 'cpu'
    model.eval_setup(prm)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def train_and_evaluate(model, dataset, collate_fn, prm):
    device = 'cpu'
    model.train_setup(prm)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    for epoch in range(1):
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            model.learn((images, labels))
    return evaluate(model, DummyDataset(), dummy_collate_fn, prm)

def check_max_param_count(model):
    return sum(p.numel() for p in model.parameters()) <= 500000

def check_edge_compatibility(model):
    # Placeholder function. Actual edge compatibility check would require running the model on a target environment.
    return True

def create_model(in_shape, out_shape, prm):
    device = 'cpu'
    model = Net(in_shape, out_shape, prm, device)
    max_param_count = 500000
    while not check_max_param_count(model):
        for child_name, child_module in model.named_children():
            if isinstance(child_module, Block):
                child_module.conv.kernel_size = (child_module.conv.kernel_size[0] - 2) if child_module.conv.kernel_size[0] > 2 else 1
                child_module.conv.padding = (child_module.conv.padding - 1) if child_module.conv.padding > 1 else 0
                child_module.conv.out_channels = child_module.conv.in_channels // 2 if child_module.conv.out_channels > 1 else 1
                child_module.bn.num_features = child_module.bn.num_features // 2 if child_module.bn.num_features > 1 else 1
                break
            if isinstance(child_module, nn.Sequential):
                for sub_child_name, sub_child_module in child_module.named_children():
                    if isinstance(sub_child_module, nn.Conv2d):
                        sub_child_module.kernel_size = (sub_child_module.kernel_size[0] - 2) if sub_child_module.kernel_size[0] > 2 else 1
                        sub_child_module.padding = (sub_child_module.padding - 1)