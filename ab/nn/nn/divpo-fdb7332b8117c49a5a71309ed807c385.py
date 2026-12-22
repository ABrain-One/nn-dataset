import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1),
            Block(32, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, kernel_size=3, stride=1, padding=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, kernel_size=3, stride=1, padding=1),
            Block(128, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __add__(self, other):
        return sum(self.parameters()) + sum(other.parameters())

def check_size(model):
    model.eval()
    x = torch.zeros(1, *in_shape)
    with torch.no_grad():
        return tuple(model(x).shape)

def create_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model_size = 500000
    net = Net(in_shape, out_shape, prm, device)
    try:
        target_size = check_size(net)
    except RuntimeError:
        raise RuntimeError("Error in model structure, cannot meet size constraint.")
    print("Initial model size: ", sum(p.numel() for p in net.parameters() if p.requires_grad))
    
    class TargetSize(*Net):
        def __init__(self, *args, **kwargs):
            super(TargetSize, self).__init__(*args, **kwargs)
            self._last_block = None
            
        def _make_layers(self, cfg):
            layers = []
            in_channels = self._in_channels
            for i, v in enumerate(cfg):
                if v == 'M':
                    layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
                else:
                    conv = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
                    layers += [conv, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                    in_channels = v
                    self._last_block = conv
            return nn.Sequential(*layers)
        
        def train_setup(self, prm):
            self.to(device)
            self.criteria = (nn.CrossEntropyLoss().to(device),)
            params = list(self.features.parameters())
            if self._last_block is not None:
                params += list(self._last_block.parameters())
            self.optimizer = torch.optim.SGD(
                params,
                lr=prm.get('lr', 0.01),
                momentum=prm.get('momentum', 0.9),
            )
        
        def learn(self, train_data):
            self.train()
            for inputs, labels in train_data:
                inputs = inputs.to(device)
                labels = labels.to(device)
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
                self.optimizer.step()
            
        def __add__(self, other):
            return sum(self.features.parameters()) + sum(other.parameters())

    while sum(p.numel() for p in net.parameters() if p.requires_grad) > model_size:
        net.features[-1] = TargetSize(*net.features)
        net.classifier = nn.Linear(net._last_block.out_channels * target_size[2] * target_size[3], out_shape[0])
        net._last_block = None
        net._in_channels = net.features[-1]._last_block.out_channels
        print("Model size reduced to: ", sum(p.numel() for p in net.parameters() if p.requires__grad))
    return net