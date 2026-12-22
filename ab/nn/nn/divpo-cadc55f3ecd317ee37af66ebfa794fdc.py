import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()


def check_shape(prm):
    return in_shape

def get_train_data_loader(dataset, prm):
    return torch.utils.data.DataLoader(dataset, batch_size=prm.get('batch_size', 32), shuffle=True)

def train_loop(model, train_data_loader, prm):
    device = torch.device('cpu')
    model.train_setup(prm)
    for inputs, labels in train_data_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        model.learn([(inputs, labels)])

def train_and_get_model(prm, in_shape, out_shape):
    prm = {**prm, 'batch_size': 64}
    dataset = torch.utils.data.TensorDataset(*[torch.rand(*s) for s in in_shape])
    train_data_loader = get_train_data_loader(dataset, prm)
    model = Net(in_shape, out_shape, prm, device='cpu')
    train_loop(model, train_data_loader, prm)
    return model

def validate_hyperparameters(prm):
    return prm

def get_final_validation_error(prm):
    prm = validate_hyperparameters(prm)
    in_shape = check_shape(prm)
    out_shape = (10, 1)
    model = train_and_get_model(prm, in_shape, out_shape)
    error_rate = 0.0
    return error_rate

def get_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_model_for_training(in_shape, out_shape, prm):
    prm = {**prm, **get_hyperparameters()}
    model = train_and_get_model(prm, in_shape, out_shape)
    return model

def check_device(device):
    return device