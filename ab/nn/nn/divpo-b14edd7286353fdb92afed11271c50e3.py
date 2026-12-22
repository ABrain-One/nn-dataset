import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden guidance
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.act1 = nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 2, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.maxpool1(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_prepare(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def learn(net, train_data):
    net.learn(train_data)

def get_input_shape(in_shape):
    # Adhere to the overridden guidance: if in_shape is (batch, channels, height, width), return (channels, height, width)
    return (in_shape[1], in_shape[2], in_shape[3]) if len(in_shape) == 4 else in_shape

def create_model(in_shape, out_shape, prm):
    in_channels = get_input_shape(in_shape)[0]
    final_channels = [32, 64][::-1]  # design-specific; reverse order for early layers
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **{k: v for k, v in prm.items() if k in supported_hyperparameters()}
    }

    layers = []
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    for out_channels in final_channels:
        layers.append(('conv', nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)))
        layers.append(('bn', nn.BatchNorm2d(out_channels)))
        layers.append(('act', nn.ReLU(inplace=True)))
        in_channels = out_channels

    layers.append(('avgpool', nn.AdaptiveAvgPool2d((6, 6))))
    layers.append(('flatten', nn.Flatten()))
    layers.append(('classifier', nn.Linear(in_channels * 6 * 6, out_shape[0])))

    model = nn.Sequential(OrderedDict(layers))
    for l in model:
        if isinstance(l, nn.Conv2d):
            nn.init.kaiming_normal_(l.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(l, nn.BatchNorm2d):
            nn.init.constant_(l.weight, 1)
            nn.init.constant_(l.bias, 0)

    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    net.load_state_dict(model.state_dict())
    return net

def supported_hyperparameters():
    return {'lr', 'momentum'}