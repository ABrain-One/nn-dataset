import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = nn.Sequential(
            Block(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1),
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return "TinyAlexNet"

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) == 4, "bad shape: {}".format(shape)
    assert shape[1] in {1, 3}, "channels not in {1,3}: {}".format(shape)

def validate_prm(prm):
    assert isinstance(prm, dict)
    assert 'lr' in prm, "no lr"
    assert isinstance(prm['lr'], (int, float)), "bad lr: {}".format(prm.get('lr', None))
    assert 'momentum' in prm, "no momentum"
    assert isinstance(prm['momentum'], (int, float)), "bad momentum: {}".format(prm.get('momentum', None))

def load_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    assert isinstance(out_shape, (list, tuple))
    assert len(out_shape) == 2 and isinstance(out_shape[0], int) and isinstance(out_shape[1], int)
    validate_prm(prm)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return model.train_setup(prm), model, (0.5, 0.5), (0.5, 0.5)