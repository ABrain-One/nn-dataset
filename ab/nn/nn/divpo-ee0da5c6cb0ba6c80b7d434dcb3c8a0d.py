import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels correctly
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer2 = self.make_layer(32, 64, 2)
        self.layer3 = self.make_layer(64, 128, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, in_channels, out_channels, blocks):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_prepare(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def learn(net, train_data):
    net.learn(train_data)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_input_channels(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def get_output_channels(out_shape):
    return out_shape[1] if len(out_shape) == 3 else out_shape[0]

def get_spatial_size(out_shape):
    return out_shape[2]

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def analyze_output_shape(in_shape, out_channels_override=None):
    in_channels = get_input_channels(in_shape)
    spatial_size = get_spatial_size(in_shape)
    effective_out_channels = out_channels_override or in_channels
    return (effective_out_channels, spatial_size, spatial_size)

def count_params(net):
    return net.count_params()

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0)

def design_model(in_shape, out_shape, prm):
    in_channels = get_input_channels(in_shape)
    effective_out_channels = out_channels_override = None
    if len(in_shape) == 4:
        effective_out_channels = in_channels
    else:
        effective_out_channels = out_shape[0]

    if count_params(Net(in_shape, out_shape, prm, get_device())) > 500000:
        out_channels_override = effective_out_channels // 2

    net = Net(
        in_shape,
        analyze_output_shape(in_shape, out_channels_override),
        prm,
        get_device()
    )

    prm = {
        'lr': get_learning_rate(prm),
        'momentum': get_momentum(prm),
        'weight_decay': get_weight_decay(prm)
    }

    return train_prepare(net, prm)[0]