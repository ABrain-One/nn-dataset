import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]

        self.conv1 = Block(self.in_channels, 64, stride=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block1 = self._make_block(64, 64, 1)

        self.conv2 = Block(64, 128, stride=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = self._make_block(128, 128, 1)

        self.conv3 = Block(128, 256, stride=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block3 = self._make_block(256, 256, 1)

        self.conv4 = Block(256, 512, stride=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block4 = self._make_block(512, 512, 1)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def _make_block(self, in_channels, out_channels, num_blocks):
        layers = []
        for i in range(num_blocks):
            layers.append(Block(in_channels, out_channels))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.block1(x)

        x = self.conv2(x)
        x = self.pool2(x)
        x = self.block2(x)

        x = self.conv3(x)
        x = self.pool3(x)
        x = self.block3(x)

        x = self.conv4(x)
        x = self.pool4(x)
        x = self.block4(x)

        x = self.avgpool(x)
        x = x.flatten(1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

parameters = {
    'lr': 0.01,
    'momentum': 0.9,
    'input_size': (3, 32, 32),
    'batch_size': 50,
    'num_epochs': 10,
    'in_channels': 3,
    'out_channels': (64, 128, 256, 512),
    'init_features': 64,
    'drop_rate': 0.0,
    'num_classes': 10,
    'growth_rate': 32,
    'compression_rate': 0.5,
    'round_nearest': 8,
    'scale_rate': 1.07,
    'num_blocks': [6, 12, 24, 16],
    'affine': True,
    'eps': 1e-5
}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(self, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    self.to(device)
    self.criteria = (nn.CrossEntropyLoss().to(device),)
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
        nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        self.optimizer.step()

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model.train_setup = MethodType(train_setup, model)
    model.learn = MethodType(learn, model)
    return model

def check_train_setup(model):
    assert isinstance(model, Net), 'model must be of type Net'
    assert callable(model.train_setup), 'train_setup method is missing'
    assert callable(model.learn), 'learn method is missing'

# Example of usage:
# model = create_model((3, 32, 32), (10,), prm)
# model.eval()
# inputs = torch.randn(50, 3, 32, 32)
# outputs = model(inputs)