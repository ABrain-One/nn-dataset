import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super(Block, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            Block(128, 256, stride=2)
        )
        self.features = nn.Sequential(
            Block(256, 256),
            Block(256, 256),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self._set_dtype(prm.get('dtype', torch.float32))

    def _set_dtype(self, dtype):
        self.to(dtype)
        for module in self.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                module.to(dtype)

    def forward(self, x):
        x = self.stem(x)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(params={sum(p.numel() for p in self.parameters() if p.requires_grad)})'

def check_args(args):
    if not isinstance(args, list) or len(args) < 2:
        raise ValueError("args must be a list of at least 2 elements: [in_shape, out_shape]")
    if not all(isinstance(i, int) for i in args[:2]):
        raise ValueError("First 2 elements of args must be integers")
    if len(args) > 2 and not isinstance(args[2], dict):
        raise ValueError("Third element of args must be a dictionary")

class NetFactory:
    def __init__(self):
        pass

    def __call__(self, in_shape, out_shape, prm, device):
        check_args(in_shape)
        check_args(out_shape)
        assert isinstance(prm, dict), 'prm must be a dictionary'
        assert isinstance(device, torch.device), 'device must be a torch.device instance'

        # Derive input channels from in_shape for compatibility with evaluation script
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]

        # Create the network instance
        net = Net(in_shape, out_shape, prm, device)

        # Return the initialized network
        return net