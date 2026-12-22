import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(128 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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

# Hyperparameters based on the given constraint
lr = 0.01
momentum = 0.9
weight_decay = 0.0005
dropout = 0.3

# Target parameters count. Based on TinyVGG.
params_count = 500000

# Simplify the network to fit the parameter count
simplify_threshold = 0.5

# ---- Auto-generated simplify function ----
def simplify_block(block, threshold=0.5):
    layers = []
    for child_layer in block.children():
        if any(p.numel() / sum(p.numel() for p in block.parameters()) < threshold for p in child_layer.parameters()):
            layers.append(child_layer)
        else:
            # Recursively simplify child blocks
            for l in simplify_block(child_layer, threshold):
                layers.append(l)
    return layers

# Define a hook to update the architecture while simplifying
def update_architecture(block, parent_module):
    simplified_block = simplify_block(block, simplify_threshold)[-1]
    parent_module.children().__next__().replace_module(block, simplified_block)

# ---- Main network construction (after simplifying blocks based on the threshold) ----
def make_layers(cfg, in_channels, prm):
    layers = []
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            # Use the simplify hook to update the architecture
            conv_layer = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            layers += [conv_layer, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)

def create_feature_extractor(arch_config, in_channels, prm):
    layers = []
    for layer_cfg in arch_config:
        if isinstance(layer_cfg, list):
            block = nn.Sequential(*layers)
            layers = []

            # Use the simplify hook to update the architecture
            for child_layer in block.children():
                layers.append(child_layer)

            # Update the parent module with the simplified block
            for m in block.children():
                block = m
                update_architecture(block, m)
        else:
            layers.append(layer_cfg(in_channels))
            in_channels = layer_cfg(in_channels).out_channels
    return nn.Sequential(*layers)

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay', 'dropout'}

to_train = False

def train_setup(prm):
    global to_train
    to_train = True
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    weight_decay = prm.get('weight_decay', 0.0005)
    dropout = prm.get('dropout', 0.3)

def update_dropout(layer, dropout):
    if isinstance(layer, (nn.Dropout, nn.Dropout2d)):
        layer.p = dropout
    for child in layer.children():
        update_dropout(child, dropout)

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay', 'dropout'}

def make_layers(cfg, in_channels, prm):
    dropout = prm.get('dropout', 0.3)
    layers = []
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            out_channels = v
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Dropout2d(p=dropout)
            ]
            in_channels = out_channels
    return nn.Sequential(*layers)

def __repr__(self):
    return f'{self.__class__.__name__}(in_channels={self.in_channels}, out_channels={self.out_channels})'

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv1(x)))

    def __repr__(self):
        return f'{self.__class__.__name__}(in_channels={self.in_channels}, out_channels={self.out_channels})'

    def prune_conv1(self, prune_ratio):
        weight_vector = self.conv1.weight.flatten()
        k = int(len(weight_vector) * prune_ratio)
        threshold = torch.topk(torch.abs(weight_vector), k)[0].max().item()
        mask = torch.abs(weight_vector) > threshold