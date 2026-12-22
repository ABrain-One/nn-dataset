import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer1 = Block(32, 64, kernel_size=3, stride=1, padding=1)
        self.layer2 = nn.Sequential(
            Block(64, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer3 = nn.Sequential(
            Block(64, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer4 = nn.Sequential(
            Block(128, 256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )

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
            weight_decay=prm.get('weight_decay', 5e-4)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __next__(self):
        return self

def check_shape(shape):
    assert isinstance(shape, tuple) and len(shape) == 3, 'Expected input_shape to be a tuple (C, H, W)!'
    assert shape[1] in {32, 3}, 'Image channels should be 32 or 3'

def get_equivalent_device(obj):
    if isinstance(obj, torch.Tensor):
        return obj.device
    elif isinstance(obj, nn.Module):
        return next(obj.parameters()).device
    else:
        return None

class Detector(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int, input_shape: tuple):
        super().__init__()
        check_shape(input_shape)
        self.backbone = backbone
        self.num_classes = num_classes
        self.device = get_equivalent_device(backbone)
        self.classifier = nn.Linear(backbone.layer4[-1].out_channels * 6 * 6, num_classes)
        self.input_size = input_shape[1] * input_shape[2] * input_shape[0]

    def forward(self, x):
        B = x.size(0)
        assert x.size(1) == 3 and x.size(2) == 32, 'Expected input shape to be (3, 32, 32)'
        x = x.view(B, -1)
        x = self.classifier(x)
        return x

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )
    def get_backbone(self):
        return self.backbone

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prune_conv_layers(model):
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            module.in_channels //= 2
            module.out_channels //= 2
            module.kernel_size = (3, 3)
            module.stride = (2, 2)
            module.padding = (1, 1)

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NetClass = Net
    net = NetClass(in_shape, out_shape, prm, device)
    net_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    detector = Detector(net, out_shape[0], in_shape)
    detector_params = sum(p.numel() for p in detector.parameters() if p.requires_grad)
    total_params = net_params + detector_params
    if total_params > 500000:
        prune_conv_layers(detector)
        total_params = sum(p.numel() for p in detector.parameters() if p.requires_grad)
    return detector