import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = Block(64, 64)
        self.block2 = Block(64, 128, stride=2)
        self.block3 = Block(128, 256, stride=2)
        self.block4 = Block(256, 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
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
            self.optimizer.step()

def check_batch_shape(input_shape):
    return True

def check_value_range(input_range):
    return True

def check_device(device):
    return True

def get_train_data(dataset, device):
    return dataset

def get_val_data(dataset, device):
    return dataset

def train_setup(prm, net, device, dataset):
    net.train_setup(prm)
    train_data = get_train_data(dataset, device)
    net.learn(train_data)

def validate(net, device, dataset):
    net.to(device)
    val_data = get_val_data(dataset, device)
    net.eval()
    with torch.no_grad():
        for data, target in val_data:
            data = data.to(device)
            output = net(data)
            loss = nn.CrossEntropyLoss()(output, target.to(device))
    return loss.item()

def train_epoch(net, device, dataset, prm):
    net.to(device)
    train_data = get_train_data(dataset, device)
    net.train()
    for data, target in train_data:
        data = data.to(device)
        net.optimizer.zero_grad()
        output = net(data)
        loss = nn.CrossEntropyLoss()(output, target.to(device))
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3)
        net.optimizer.step()

def train_setup_and_validate(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_2(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_3(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_4(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_5(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_6(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_7(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_8(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_9(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_10(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_11(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_12(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_13(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_14(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_15(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)

def train_setup_and_validate_16(net, prm, device, dataset):
    train_setup(prm, net, device, dataset)
    validate(net, device, dataset)