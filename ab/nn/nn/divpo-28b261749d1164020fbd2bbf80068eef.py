import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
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
        self.stem = Block(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1)
        self.layer1 = nn.Sequential(Block(32, 32), Block(32, 32))
        self.layer2 = nn.Sequential(Block(32, 64, stride=2), Block(64, 64))
        self.layer3 = nn.Sequential(Block(64, 128, stride=2), Block(128, 128))
        self.layer4 = nn.Sequential(Block(128, 256, stride=2), Block(256, 256))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self._last_channels = 256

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

    def __add_block(self, in_channels, out_channels, stride=1, name=None):
        layers = []
        layers.append(Block(in_channels, out_channels, stride=stride))
        return nn.Sequential(*layers)

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.dispose()

    def dispose(self):
        self.stem = None
        self.layer1 = None
        self.layer2 = None
        self.layer3 = None
        self.layer4 = None
        self.avgpool = None
        self.classifier = None
        self._last_channels = None
        self.criteria = None
        self.optimizer = None
        self.device = None
        del self

    def __del__(self):
        try:
            self.dispose()
        except:
            pass

    def __delitem__(self, s):
        for k in list(self.state_dict()):
            if s in k:
                print('Pruning ' + k)
                del self.state_dict()[k]

    def prune(self, amount):
        c = list(self.state_dict().keys())[0].split('.')
        c = int(c[1])
        if amount < 1:
            amount = int(amount * c)
        amount = int(amount)
        print('Removing %d filters of %d' % (amount, c))
        for k in list(self.state_dict().keys()):
            if k.startswith('module.'):
                k = k[len('module.'):]
            if k.startswith('conv'):
                v = self.state_dict()[k]
                if len(v.shape) == 4:
                    print('Pruning %s' % k)
                    v.data[:, :amount] = 0

    def prune_low_magnitude(self, amount=0.5):
        """
        Prune the model to a smaller size. This is non destructive meaning that it will not recreate
        the model.
        """
        # NOTE: This is a naive version. It will remove the smallest magnitude weight connections.
        # A smarter approach consists to only remove the smallest magnitude weight connections that are
        # also not used by any top-5 Activations

        # Get the unique layers
        layers = sorted(set(self.modules()))

        # Get the parameters for each layer
        parameters = []
        for layer in layers:
            for parameter_name, parameters in layer.named_parameters():
                parameters = parameters.view(-1)
                parameters = parameters.cpu()
                parameters = parameters.numpy()
                parameters = np.abs(parameters).sum(0)
                parameters = parameters / np.abs(parameters).sum()
                parameters = parameters.astype(np.float32)
                parameters = torch.from_numpy(parameters)
                parameters = parameters.view(-1)
                parameters = parameters.cuda()
                parameters = (parameters, parameter_name)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)
                parameters = (layer, parameters)