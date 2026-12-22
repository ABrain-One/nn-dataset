import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def learn_rate(prm):
    return prm.get('lr', 0.01)

def get_size(obj, count_bytes=False):
    size = 0
    if isinstance(obj, dict):
        size += len(obj)
        for v in obj.values():
            size += get_size(v, count_bytes)
    elif isinstance(obj, (list, tuple, set)):
        size += len(obj)
        for item in obj:
            size += get_size(item, count_bytes)
    elif isinstance(obj, torch.Tensor):
        if count_bytes:
            size += obj.element_size() * obj.nelement()
        else:
            size += 1
    return size

def train_count(model, in_shape):
    return sum(p.numel() for p in model.parameters())

def design_model(in_shape, out_shape, prm):
    prm = prm.copy()
    device = torch.device('cpu')
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    TARGET_PARAMS = 500000
    TARGET_SIZE_AFTER_FIRST_LAYERS = 100000
    FIRST_LAYER_CHANNELS = 3
    next_layer_channels = FIRST_LAYER_CHANNELS

    train_input = torch.empty((1, *in_shape[1:]), dtype=torch.float32)
    target_params = TARGET_PARAMS
    best_loss = float('inf')
    best_structure = None

    for channels in [8, 16, 32, 64]:
        layers = []
        in_channels = next_layer_channels
        out_channels = channels
        layer_channels = [in_channels] + [out_channels] * 2
        layer_filters = [3] * 2
        layer_strides = [1, 2]

        for in_ch, out_ch, filter, stride in zip(layer_channels[:-1], layer_channels[1:], layer_filters, layer_strides):
            layer_params = get_size(
                Net([in_ch, *train_input.shape[1:]], out_shape, prm, device),
                count_bytes=True
            )
            if layer_params > target_params:
                break

            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=filter, stride=stride, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            next_layer_channels = out_ch

        layer_size = get_size(layers)
        if layer_size > TARGET_SIZE_AFTER_FIRST_LAYERS:
            continue

        total_params = get_size(
            Net(in_shape, out_shape, prm, device),
            count_bytes=True
        )
        if total_params > TARGET_PARAMS:
            continue

        model = Net(in_shape, out_shape, prm, device)
        model.layer1 = nn.Sequential(*layers)
        model.layer2 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        model.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        model_size = get_size(model, count_bytes=True)
        if model_size <= TARGET_PARAMS:
            best_loss = 0
            best_structure = model

    if best_structure is None:
        raise ValueError("No valid model structure found.")

    for name, param in best_structure.named_parameters():
        if name == 'classifier.weight':
            fan_in = param.shape[1]
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(param, -bound, bound)
        elif name == 'classifier.bias':
            nn.init.constant_(param, 0.0)
        else:
            nn.init.kaiming_normal_(param)

    best_structure.to(device)
    best_structure.train_setup(prm)
    return best_structure