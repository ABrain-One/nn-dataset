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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        self._initialize_weights()

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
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
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        nn.init.constant_(self.classifier.weight, 0.1)
        nn.init.constant_(self.classifier.bias, 0)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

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
    return "in_shape" in prm

def get_unique_name():
    return "block_tester"

def get_learning_rate(prm):
    return prm.get("lr", 0.001)

def generate_synthetic_data(shape, dtype=torch.float32):
    return torch.rand(*shape, dtype=dtype)

def train_for_one_epoch(model, train_data, device):
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def evaluate_model(model, val_data, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def get_model_complexity_params(model):
    params = {
        "num_conv_layers": len(list(filter(lambda m: isinstance(m, nn.Conv2d), model.modules()))),
        "num_linear_layers": len(list(filter(lambda m: isinstance(m, nn.Linear), model.modules()))),
        "num_pooling_layers": len(list(filter(lambda m: isinstance(m, nn.MaxPool2d), model.modules()))),
        "num_activation_layers": len(list(filter(lambda m: isinstance(m, (nn.ReLU, nn.BatchNorm2d)), model.modules()))),
    }
    return params

def get_model_memory_usage(model, input_size):
    model.eval()
    input_tensor = torch.zeros(*input_size)
    mem_params = sum(p.numel() * p.element_size() for p in model.parameters())
    mem_input = input_tensor.element_size() * input_tensor.nelement()
    return mem_params, mem_input

def prune_model(model, percent):
    total_params = sum(p.numel() for p in model.parameters())
    params_to_remove = int(total_params * percent)
    sorted_weights = sorted(model.parameters(), key=lambda p: p.numel(), reverse=True)
    num_removed = 0
    for weight in sorted_weights:
        if num_removed >= params_to_remove:
            break
        zero_tensor = torch.zeros_like(weight)
        weight.data.copy_(zero_tensor)
        num_removed += weight.numel()
    return model

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)