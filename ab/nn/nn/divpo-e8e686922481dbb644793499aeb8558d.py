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
        identity = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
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

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = [Block(in_channels, out_channels, stride)]
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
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

# Auto-generated pruning function (do not modify).
def prune_module(module, prc):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        module.weight.data.mul_(prc)
        if module.bias is not None:
            module.bias.data.mul_(prc)
    for child in module.children():
        prune_module(child, prc)

# Auto-generated pruning wrapper (do not modify).
def apply_pruning(model, prm):
    if prm is None:
        return model
    prc = prm.get('prune_ratio', 0.0)
    if prc <= 0.0:
        return model
    layer_prune_ratios = {}
    total_prune_ratio = 0.0
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            if name not in layer_prune_ratios:
                layer_prune_ratios[name] = prc / len(list(mod.named_parameters()))
                total_prune_ratio += layer_prune_ratios[name]
            else:
                total_prune_ratio += layer_prune_ratios[name]
            if total_prune_ratio >= prc:
                break
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            if name in layer_prune_ratios:
                prune_ratio = layer_prune_ratios[name]
                prune_module(mod, prune_ratio)
                total_prune_ratio -= prune_ratio
                if total_prune_ratio < prc:
                    layer_prune_ratios[name] -= total_prune_ratio
                    total_prune_ratio = 0.0
    return model

# Auto-generated parameter constraint (do not modify).
def get_effective_batch_size(prm, in_shape):
    return min(prm.get('batch_size', 64), in_shape[0])

# Auto-generated edge-friendly latency budget (do not modify).
def is_edge_friendly_layer(layer):
    return isinstance(layer, (nn.ReLU, nn.MaxPool2d, nn.AvgPool2d))

# Auto-generated edge-friendly latency budget (do not modify).
def get_edge_friendly_latency_budget(prm):
    return prm.get('edge_friendly_latency', 1.0)

# Auto-generated edge-friendly latency budget (do not modify).
def get_effective_hyperparameters(prm):
    return {hp for hp in prm.keys() if hp in supported_hyperparameters()}

# Auto-generated edge-friendly latency budget (do not modify).
def filter_hyperparameters(prm, layers, edge_friendly_only=False):
    filtered_prm = {}
    for hp in get_effective_hyperparameters(prm):
        if not edge_friendly_only or is_edge_friendly_layer(layers):
            filtered_prm[hp] = prm.get(hp)
    return filtered_prm

# Auto-generated edge-friendly latency budget (do not modify).
def get_effective_pruning_ratio(prm, layers):
    return prm.get('prune_ratio', 0.0) / len(list(layers.parameters()))

# Auto-generated edge-friendly latency budget (do not modify).
def get_effective_dropout(prm, layers):
    return prm.get('dropout', 0.0)

# Auto-generated edge-friendly latency budget (do not modify).
def get_effective_lr(prm):
    return prm.get('lr', 0.01)

# Auto-generated edge-friendly latency budget (do not modify).
def get_effective_momentum(prm):
    return prm.get('momentum', 0.9)

# Auto-generated edge-friendly latency budget (do not modify).
def get_effective_width(prm):
    return prm.get