import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.conv1 = Block(in_channels, 64, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = Block(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = Block(128, 256, kernel_size=3, stride=1, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(256, 1024)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.conv3(x)
        x = self.pool3(x)
        x = x.mean(dim=(2, 3))
        x = self.fc1(x)
        x = self.dropout(x)
        x = self.fc2(x)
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

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_input_size(prm):
    return (3, prm.get('image_size', 32), prm.get('image_size', 32))

class Net_with_input(Net):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__(in_shape, out_shape, prm, device)
        self._input_size = prm_to_input_size(prm)

    def get_input_size(self):
        return self._input_size

    def train_setup(self, prm):
        self._input_size = prm_to_input_size(prm)
        super().train_setup(prm)

    def learn(self, train_data):
        self._input_size = prm_to_input_size(self.prm)
        super().learn(train_data)

    def forward(self, x):
        assert x.shape[-1] == self._input_size[2]
        assert x.shape[-2] == self._input_size[1]
        assert x.shape[1] == self._input_size[0]
        return super().forward(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_input_size(prm):
    return (3, prm.get('image_size', 32), prm.get('image_size', 32))

class Net_with_input(Net):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__(in_shape, out_shape, prm, device)
        self._input_size = prm_to_input_size(prm)

    def get_input_size(self):
        return self._input_size

    def train_setup(self, prm):
        self._input_size = prm_to_input_size(prm)
        super().train_setup(prm)

    def learn(self, train_data):
        self._input_size = prm_to_input_size(self.prm)
        super().learn(train_data)

    def forward(self, x):
        assert x.shape[-1] == self._input_size[2]
        assert x.shape[-2] == self._input_size[1]
        assert x.shape[1] == self._input_size[0]
        return super().forward(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_input_size(prm):
    return (3, prm.get('image_size', 32), prm.get('image_size', 32))

class Net_with_input(Net):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__(in_shape, out_shape, prm, device)
        self._input_size = prm_to_input_size(prm)

    def get_input_size(self):
        return self._input_size

    def train_setup(self, prm):
        self._input_size = prm_to_input_size(prm)
        super().train_setup(prm)

    def learn(self, train_data):
        self._input_size = prm_to_input_size(self.prm)
        super().learn(train_data)

    def forward(self, x):
        assert x.shape[-1] == self._input_size[2]
        assert x.shape[-2] == self._input_size[1]
        assert x.shape[1] == self._input_size[0]
        return super().forward(x)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_to_input_size(prm):
    return (3, prm.get('image_size', 32), prm.get('image_size', 32))

class Net_with_input(Net):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__(in_shape, out_shape, prm, device)
        self._input_size = prm_to_input_size(prm)

    def get_input_size(self):
        return self._input_size

    def train_setup(self, prm):
        self._input_size = prm_to_input_size(prm)
        super().train_setup(prm)

    def learn(self, train_data):
        self._input_size = prm_to_input_size(self.prm)
        super().learn(train_data)

    def forward(self, x):
        assert x.shape[-1] == self._input_size[2]
        assert x.shape[-2] == self._input_size[1]
        assert x.shape[1] == self._input_size