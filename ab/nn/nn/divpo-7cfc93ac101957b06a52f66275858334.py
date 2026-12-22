import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        self._init_weights()

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_val_split(dataset):
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    return torch.utils.data.random_split(dataset, [train_size, val_size])

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
    train_dataset, val_dataset = train_val_split(train_dataset)
    train_data = torch.utils.data.DataLoader(train_dataset, batch_size=prm.get('batch_size', 32), shuffle=True)
    return net, device, train_data

def get_input_shape(dataset):
    try:
        sample_image = dataset[0][0]
        return (len(sample_image),) + (sample_image.shape[1], sample_image.shape[2])
    except TypeError:
        return (len(dataset[0][0]),) + (dataset[0][0].shape[1], dataset[0][0].shape[2])

def make_model(prm):
    in_shape = get_input_shape(torchvision.datasets.CIFAR10(root='./data', train=True, download=True))
    out_shape = (len(torchvision.datasets.CIFAR10(root='./data', train=True, download=True)[0][1]),)
    return Net(in_shape, out_shape, prm, device)

def get_model_complexity_info(model, input_size, as_strings=True, print_per_layer_stat=True, as_nested_dict=False):
    import torchvision.models as models
    import re
    import math

    def get_stat(name):
        matcher = re.search(r'(conv|linear|bn)(\d+)', name)
        if matcher is None:
            return {}
        module_type, module_index = matcher.groups()
        return {
            'type': module_type,
            'depth': int(module_index),
            'out_channels': getattr(model, f'{module_type}{module_index}').out_channels
        }

    def add_stat(stats, name, module):
        stat = get_stat(name)
        if len(stat) == 0:
            return
        if 'depth' not in stat or stat['depth'] > max_depth:
            return
        key = (stat['type'], stat['depth'])
        if key not in stats:
            stats[key] = {'out_channels': 0, 'params': 0, 'macs': 0}
        stats[key]['out_channels'] += stat['out_channels']
        stats[key]['params'] += sum(p.numel() for p in module.parameters() if p.requires_grad)
        stats[key]['macs'] += stat['out_channels'] * 2 * input_size[1] * input_size[2]

    def count_hooks(module, input, output):
        for name, child_module in module.named_children():
            add_stat(stats, name, child_module)

    stats = {}
    max_depth = max(get_stat(name)['depth'] for name in model.named_children())

    model.apply(count_hooks)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_macs = sum(stats[key]['macs'] for key in stats)

    if as_nested_dict:
        nested_dict = {}
        for (module_type, depth), stat in stats.items():
            nested_dict.setdefault(module_type, {})
            nested_dict[module_type].setdefault(depth, {})
            nested_dict[module_type][depth].update({
                'out_channels': stat['out_channels'],
                'params': stat['params'],
                'macs': stat['macs']
            })
        return nested_dict, total_params,