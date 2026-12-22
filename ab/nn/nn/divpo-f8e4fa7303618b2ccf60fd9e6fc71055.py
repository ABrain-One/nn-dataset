import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(p=prm.get('dropout', 0.2))
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = self._make_layer(32, 32, 2, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.dropout1(x)
        x = self.layer1(x)
        x = self.layer2(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_loop(model, dataloader, device):
    model.train()
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        model.optimizer = optimizer
        model.learn((inputs, labels))

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model_size_limit = 500000
    params = model.count_params()
    if params > model_size_limit:
        prm['width_mult'] = model_size_limit / params
        for n, m in model.named_modules():
            if n != 'classifier':
                if isinstance(m, nn.Conv2d):
                    m._is_mobile = True
                    m.kernel_size = _make_divisible(m.kernel_size, prm['width_mult'])
                    m.stride = _make_divisible(m.stride, prm['width_mult'])
                    m.padding = _make_divisible(m.padding, prm['width_mult'])
                    m.out_channels = _make_divisible(m.out_channels, prm['width_mult'])
                    if isinstance(m, MobileInvertedConv):
                        m.bn = nn.BatchNorm2d(m.out_channels)
                elif isinstance(m, nn.Linear):
                    m.in_features = _make_divisible(m.in_features, prm['width_mult'])
                    m.out_features = _make_divisible(m.out_features, prm['width_mult'])
        params = model.count_params()
        if params > model_size_limit:
            raise ValueError(f"Cannot meet model size limit after width scaling. Current params: {params}")
        model.to(device)
        train_loop(model, in_shape, out_shape, prm, device)
    return model

def _make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < v:
        new_v += divisor
    return new_v

class MobileInvertedConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1, act_layer=nn.SiLU):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.kernel_size = kernel_size
        self.padding = padding
        self.groups = groups
        self.act = act_layer()
        self.bn = nn.BatchNorm2d(out_channels)

        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.act1 = self.act
        self.squeeze_excite = nn.Identity()
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = self.act

        self._is_mobile = False

    def forward(self, x):
        identity = x

        out = self.depthwise(x)
        out = self.bn1(out)
        out = self.act1(out)

        if not self._is_mobile:
            out = self.squeeze_excite(out)

        out = self.pointwise(out)
        out = self.bn2(out)
        out = self.act2(out)

        if self.in_channels != self.out_channels or self.stride != 1:
            identity = F.avg_pool2d(identity, self.stride, self.stride)
            identity = self.bn(identity)

        return out + identity

def check_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

in_shape = (3, 32, 32)
out_shape = (10,)
prm = {'lr': 0.01, 'momentum': 0.9}

if __name__ == "__main__":
    device = check_device()
    model = get_model(in_shape, out_shape, prm)
    print(model)