import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # 3 for CIFAR-10
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net, device

def learn(net, train_data):
    net.learn(train_data)

def count_params(net):
    return net.count_params()

def get_input_shape(net):
    return (3, 32, 32)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_equivalent_channels(in_channels, layer_idx):
    return in_channels

def get_equivalent_width(in_channels, out_channels, layer_idx):
    return in_channels

def get_next_channels(in_channels, out_channels, layer_idx, layer_type):
    if layer_idx == 0:
        return in_channels
    return in_channels + out_channels

def get_next_width(in_channels, out_channels, layer_idx, layer_type):
    if layer_idx == 0:
        return in_channels
    return in_channels + out_channels

def get_first_channels(in_channels, out_channels, layer_idx, layer_type):
    return in_channels

def get_last_channels(in_channels, out_channels, layer_idx, layer_type):
    return out_channels

def get_layer_hyperparameters(layer_type):
    if layer_type == 'Conv2d':
        return {'in_channels', 'out_channels', 'kernel_size', 'stride', 'padding', 'dilation', 'groups', 'bias'}
    elif layer_type == 'Linear':
        return {'in_features', 'out_features', 'bias'}
    return set()

def get_layer_types():
    return {'Conv2d', 'Linear'}