import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.layer1 = self._make_layer(64, 64, stride=1, num_blocks=2)
        self.layer2 = self._make_layer(64, 128, stride=2, num_blocks=2)
        self.layer3 = self._make_layer(128, 256, stride=2, num_blocks=2)
        self.layer4 = self._make_layer(256, 512, stride=2, num_blocks=2)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(512 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, stride, num_blocks):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, num_blocks):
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
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.forward(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def to_device(self, device):
        self.to(device)

    def get_parameters(self):
        return self.parameters()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        return x

def supported_hyperparameters():
    return ['lr', 'momentum']

def check_shape(in_shape):
    return isinstance(in_shape, torch.Tensor) and in_shape.dim() == 4 and in_shape.size(1) in [1, 3]

def validate_shape(in_shape):
    if not check_shape(in_shape):
        raise ValueError("Input shape must be a 4D torch.Tensor with shape channels x height x width, and channels must be 1 or 3")
    return in_shape

def get_class_name(obj):
    return obj.__name__ if isinstance(obj, type) else obj.__class__.__name__

class Net_Factory(object):
    def __init__(self):
        self.args = None

    def __call__(self, *args, **kwargs):
        self.args = kwargs
        return self.get_net()

    def using_sync_bn(self):
        return False

    def get_net(self):
        net = Net(
            in_shape=validate_shape(self.args['in_shape']),
            out_shape=self.args['out_shape'],
            prm={
                'lr': self.args['lr'],
                'momentum': self.args['momentum']
            },
            device=torch.device('cpu')
        )

        if self.args['mode'] == 'train':
            net.train_setup(self.args['prm'])
        elif self.args['mode'] == 'eval':
            if self.args.get('device'):
                net.to_device(self.args['device'])

        if get_class_name(self.args.get('optimizer', None)) != 'Adam' and not self.args.get('freeze', False):
            if self.args['mode'] == 'train':
                for v in net.parameters():
                    v.requires_grad = True
        return net

    def __repr__(self):
        return get_class_name(self) + dict(self.args)