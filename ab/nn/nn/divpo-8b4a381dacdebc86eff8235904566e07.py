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
            nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            Block(32, 64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            Block(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(128, 256),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(256, 512),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(512 * 6 * 6, out_shape[0])
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        self._last_channels = 512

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
    
    def _get_name_prefix(self):
        return "Tiny_"
    def _get_param_count(self):
        return sum(p.numel() for p in self.parameters())
    def _get_in_channels(self):
        return self._last_channels

# Generate a unique name combining this block and an optional keyword (e.g. 'Fast_Tiny_Block')
def get_unique_name(existing_names, block_class, keyword=None):
    base_name = block_class.__name__
    if keyword and keyword not in existing_names:
        base_name += f"_{keyword}"
    counter = 1
    while base_name in existing_names:
        base_name = block_class.__name__ + f"_{counter}"
        counter += 1
    return base_name

class Tiny_Block(Block):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self._name = get_unique_name(existing_names=Net.get_layer_names(), block_class=Tiny_Block)

    def forward(self, x):
        return super().forward(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Detect edge device
is_edge = False

# Dummy data to determine input shape
dummy_in_shape = [1, 3, 32, 32]

def __init__(self, in_shape, out_shape, prm, device):
    self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    self.model = __class__(
        in_shape=dummy_in_shape, out_shape=out_shape, prm=prm, device=device)
    self._last_channels = self.model._get_in_channels()
    self.layer0 = self.model
    self.layer1 = Tiny_Block(self._last_channels, 32)
    self.layer2 = Tiny_Block(32, self._last_channels)

    self._name_prefix = self.model._get_name_prefix()
    self._name = f"{self._name_prefix}Tiny_Net"
    self._params = self.model._get_param_count()

    if is_edge:
        self.edge_friendly_fallback()

    def edge_friendly_fallback(self):
        # Simplify the model for faster inference on edge devices
        # This is a dummy implementation. Actual implementation should optimize the model.
        pass