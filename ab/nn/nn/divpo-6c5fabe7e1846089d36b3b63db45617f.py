import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.features = nn.Sequential(
            Block(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])
        self.to(device)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.features(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return "Net(features={}, classifier={})".format(self.features, self.classifier)

def check_bn(module):
    return any(isinstance(m, nn.BatchNorm2d) for m in module.modules())

def init_weights_he(m):
    if isinstance(m, nn.Conv2d) and check_bn(m):
        nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def init_weights_xavier(m):
    if isinstance(m, nn.Conv2d) and check_bn(m):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

class EfficientNet(nn.Module):
    def __init__(self, cfg, num_classes=1000):
        super(EfficientNet, self).__init__()
        self.features = self._make_layers(cfg)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(cfg[-2][1], num_classes)

    def _make_layers(self, cfg):
        layers = []
        in_channels = 3
        for i, (num_layers, out_channels) in enumerate(cfg):
            for j in range(num_layers):
                layers.append(Block(in_channels, out_channels))
                in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

def supported_hyperparameters():
    return {'lr', 'momentum'}

def export_model(in_shape, out_shape, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = [
        [1, 32], [2, 16], [2, 24], [2, 40],
        [2, 80], [3, 112], [3, 192], [4, 480],
        [1, 640], [2, 640], [3, 640], [1, 960],
        [1, 1280]
    ]
    model = EfficientNet(cfg, num_classes=out_shape[0])
    model.to(device)

    # Dummy input for model initialization
    dummy_input = torch.randn(1, in_shape[1], in_shape[2], in_shape[3])
    dummy_input = dummy_input.to(device)

    # Initialize weights using He initialization
    model.apply(init_weights_he)

    # Create an optimizer and criterion
    optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    criterion = nn.CrossEntropyLoss()

    # Training setup
    model.train()
    for inputs, labels in [(dummy_input, torch.zeros(1, dtype=torch.long))]:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    # Wrap model to adhere to export protocol
    net = Net(in_shape, out_shape, prm, device)
    net.features = model.features
    net.classifier = model.classifier
    net.optimizer = optimizer
    net.criteria = (criterion,)

    return net