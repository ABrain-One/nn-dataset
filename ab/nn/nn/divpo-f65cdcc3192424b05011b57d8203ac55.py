import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.layer1 = self._make_layer(32, 32, 2)
        self.layer2 = self._make_layer(32, 64, 2, stride=2)
        self.layer3 = self._make_layer(64, 128, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)
        
    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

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
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += self.downsample(residual)
        out = self.relu(out)
        
        return out

def check_shape(shape):
    return len(shape) == 4 and shape[1] in {1, 3}

def get_flops(model, dummy_input):
    flops = FlopsCounter(model)
    flops(dummy_input)
    return flops.count

class FlopsCounter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model.eval()
        self.hooks = []
        self.count = 0

    def hook(self, module, input, output):
        self.count += 1

    def add_hooks(self):
        for module in self.model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                hook = self.hook
                module.register_forward_hook(hook)
                self.hooks.append(hook)

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()

    def __call__(self, *args, **kwargs):
        self.count = 0
        self.add_hooks()
        self.model(*args, **kwargs)
        self.remove_hooks()
        return self.count

def check_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_num_params(model_cfg, in_shape):
    model = Net(in_shape, out_shape=(10,), prm={}, device=torch.device('cpu'))
    model.load_state_dict(model_cfg)
    return check_trainable_params(model)

def train_for_one_epoch(model, criterion, optimizer, data_loader):
    model.train()
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(model.device), targets.to(model.device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

def get_model_complexity_info(model, input_size, as_string=True):
    input_size = [input_size[1], 32, 32]
    dummy_input = torch.randn(1, *input_size, device='cpu')
    model = model.to('cpu')
    torch.backends.cudnn.benchmark = True
    flops = get_flops(model, dummy_input)
    params = sum(p.numel() for p in model.parameters())
    result = {'flops': flops, 'params': params}
    if as_string:
        result = f'Params: {params:,}; FLOPS: {flops:,}'
    return result

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_lr_scheduler(optimizer, prm):
    if prm.get('lr_scheduler') == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    return None

def train_setup(model, prm):
    device = torch.device('cpu')
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    criterion = nn.CrossEntropyLoss()
    lr_scheduler = get_lr_scheduler(optimizer, prm)
    return model, optimizer, criterion, lr_scheduler

def train_model(model, train_data, prm, num_epochs=10):
    model, optimizer, criterion, lr_scheduler = train_setup(model, prm)
    for epoch in range(num_epochs):
        train_for_one_epoch(model, criterion, optimizer, train_data)