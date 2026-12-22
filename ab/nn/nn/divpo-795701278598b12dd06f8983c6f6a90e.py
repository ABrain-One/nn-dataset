import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 2, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 128, 2, 2)
        self.layer4 = self._make_layer(128, 256, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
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
            self.downsample = None

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_hyperparameters(prm):
    for hp in prm:
        if hp not in supported_hyperparameters():
            raise ValueError(f"Unsupported hyperparameter: {hp}")

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_dropout(prm):
    return prm.get('dropout', 0.0)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0)

def get_batch_size(prm):
    return prm.get('batch_size', 64)

def get_epochs(prm):
    return prm.get('epochs', 10)

def get_in_channels(shape):
    return shape[1] if len(shape) == 4 else shape[0]

def get_image_size(shape):
    return (shape[2], shape[3])

def get_num_classes(shape):
    return shape[0]

def get_device(prm):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_setup(model, prm):
    device = get_device(prm)
    model.train_setup(prm)
    model.to(device)
    return model, device

def learn(model, train_data, prm):
    device = get_device(prm)
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
        model.optimizer.step()

def forward(model, x):
    return model(x)

def get_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_total_params(model):
    return sum(p.numel() for p in model.parameters())

def get_model_size(model):
    return get_total_params(model) * 4 / 1024 ** 2

def get_max_params(model):
    return get_params(model) * 10

def get_num_layers(model):
    return len(list(model.children()))

def get_layer_names(model):
    return [k for k, _ in model.named_children()]

def get_layer_channels(model):
    layer_channels = {}
    for k, m in model.named_children():
        if isinstance(m, nn.Conv2d):
            layer_channels[k] = m.out_channels
    return layer_channels

def get_layer_output_channels(model):
    layer_channels = get_layer_channels(model)
    return layer_channels[max(layer_channels)]

def get_layer_input_channels(model):
    layer_channels = get_layer_channels(model)
    return layer_channels[min(layer_channels)]

def get_layer_input_size(model):
    return get_layer_input_channels(model)

def get_layer_output_size(model):
    return get_layer_output_channels(model)

def get_layer_output_shape(model):
    return (get_layer_output_channels(model), 32, 32)

def get_layer_output_height(model):
    return get_layer_output_shape(model)[1]

def get_layer_output_width(model):
    return get_