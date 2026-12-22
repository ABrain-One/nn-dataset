import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 2)
        self.layer2 = self._make_layer(32, 64, 2, stride=2)
        self.layer3 = self._make_layer(64, 128, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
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
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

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

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_mean_params(model):
    return sum(p.numel() for p in model.parameters()) / len(list(model.parameters()))

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def get_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_next_multiple(x, base):
    return ((x - 1) // base + 1) * base

def get_closest_valid_shape(in_shape, out_shape, prm, device):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    C, H, W = in_channels, in_shape[2], in_shape[3]
    num_classes = out_shape[0]

    # Fixed configuration for efficient layer sequences
    layer_config = [64, 64, 128, 128, 256, 256, 512, 512, 512]
    min_channels = min(layer_config)

    # Derive valid image size with respect to layer configuration
    stride = 1
    for channels in layer_config:
        if get_mean_params(Net((C, H, W), (num_classes,), prm, device)) <= 500000:
            min_channels = channels
            break

    # Adjust channels and image size for the minimum required channels
    min_channels = min(min_channels, in_channels)
    min_H = get_next_multiple(H, stride)
    min_W = get_next_multiple(W, stride)

    # Enforce 32x32 input size due to pretrained backbone limitations
    return (C, 32, 32) if min_H > 32 or min_W > 32 else (C, min_H, min_W)

def train_and_get_model(in_shape, out_shape, prm, device):
    valid_shape = get_closest_valid_shape(in_shape, out_shape, prm, device)
    model = Net(valid_shape, out_shape, prm, device)
    model.learn_setup(prm)
    train_data = [
        (torch.randn(4, *valid_shape), torch.randint(0, out_shape[0], (4,)))
        for _ in range(5)
    ]
    model.learn(train_data)
    return model

def prune_model(model, prm):
    total_params = get_parameter_count(model)
    target_params = get_mean_params(model) * (1 - prm['dropout'])
    module_list = [model.conv1, model.bn1, model.relu, model.maxpool, model.layer1, model.layer2, model.layer3, model.avgpool]
    
    for module in module_list:
        if get_parameter_count(module) > target_params:
            module.to_sparse()
        else:
            for child in module.children():
                prune_model(child, prm)

def prune_model_by_percentage(model, percentage):
    total_params = get_parameter_count(model)
    target_params = total_params