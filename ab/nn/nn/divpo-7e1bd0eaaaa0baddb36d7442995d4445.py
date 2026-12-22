import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=(not use_bn)),
            nn.ReLU(inplace=True)
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32)
        self.layer2 = nn.Sequential(
            Block(32, 64, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return f"{self.__class__.__name__}(params={sum(p.numel() for p in self.parameters() if p.requires_grad)}"

def check_trace(m):
    try:
        return torch.jit.trace(m, torch.rand(1, 3, 32, 32))
    except Exception:
        return None

def create_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    orig_sd = model.state_dict()
    layers = [Block(32, 32), Block(64, 128, stride=2), Block(128, 256, stride=2), Block(256, 256, stride=2)]
    for l in layers:
        try:
            sd = {k.replace('layer.', ''): v for k, v in l.state_dict().items()}
            model.load_state_dict(sd, strict=False)
        except Exception:
            pass
        try:
            trace = check_trace(l)
            if trace is not None:
                model.load_state_dict(orig_sd, strict=False)
                model = torch.jit.script(trace)
                return model
        except Exception:
            model.load_state_dict(orig_sd, strict=False)
    model.load_state_dict(orig_sd)
    return model

def get_best_channels(inp, vgg_model):
    vgg_model.eval()
    x = inp
    for layer in vgg_model.features:
        x = layer(x)
        if isinstance(layer, nn.MaxPool2d):
            if x.shape[1] == 256:
                return 256
            elif x.shape[1] == 128:
                return 128
            elif x.shape[1] == 64:
                return 64
            elif x.shape[1] == 32:
                return 32
    return 32

def supported_hyperparameters():
    return {'lr', 'momentum'}

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['lr'] = 0.01
    prm['momentum'] = 0.9

    vgg16_model = torchvision.models.vgg16(pretrained=False)
    vgg16_model.features = nn.Sequential(*[vgg16_model.features[i] for i in range(27)])

    best_channels = get_best_channels(torch.zeros_like(in_shape[0]), vgg16_model)

    if best_channels == 256:
        model.layer1 = nn.Sequential(
            Block(32, 32),
            Block(32, 32),
            Block(32, 64, stride=2)
        )
        model.layer2 = nn.Sequential(
            Block(64, 64, stride=2),
            Block(64, 128, stride=2)
        )
        model.layer3 = nn.Sequential(
            Block(128, 128, stride=2),
            Block(128, 256, stride=2)
        )
    elif best_channels == 128:
        model.layer1 = nn.Sequential(
            Block(32, 32),
            Block(32, 32),
            Block(32, 64, stride=2)
        )
        model.layer2 = nn.Sequential(
            Block(64, 64, stride=2),
            Block(64, 128, stride=2)
        )
        model.layer3 = Block(128, 128, stride=2)
    elif best_channels == 64:
        model.layer1 = nn.Sequential(
            Block(32, 32),
            Block(32, 32)
        )
        model.layer2