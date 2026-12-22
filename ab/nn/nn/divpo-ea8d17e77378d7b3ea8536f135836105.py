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
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2_1 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.layer2_2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2_1(x)
        x = self.layer2_2(x)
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
            self.optimizer.step()

    def __repr__(self):
        return self.__class__.__name__ + '(' + str(self.in_shape) + ' -> ' + str(self.out_shape) + ')'


def prm_to_shape(prm):
    return {
        'batch_size': prm.get('batch_size', 64),
        'image_size': prm.get('image_size', (3, 32, 32)),
        'channels': prm.get('channels', (3, 32, 32)),
        'depths': prm.get('depths', 1),
        'heads': prm.get('heads', 1),
        'window_size': prm.get('window_size', 7),
        'dropout': prm.get('dropout', 0.0),
    }


def get_shape(self, prm, in_shape, out_shape):
    self.in_shape = in_shape
    self.out_shape = out_shape
    self.prm = prm
    self.device = torch.device('cpu')
    self.model = Net(in_shape, out_shape, prm, self.device)
    self.model._set_device(self.device)
    return self.model


class NetModule(nn.Module):
    def __init__(self):
        super(NetModule, self).__init__()
        self.device = torch.device('cpu')
        self.model = None

    def _set_device(self, device):
        self.device = device
        self.to(device)

    def _set_model(self, model):
        self.model = model

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
        self.model.train_setup(prm)

    def learn(self, train_data):
        self.model.learn(train_data)

    def train_setup(self, prm):
        self.model.train_setup(prm)

    def learn(self, train_data):
        self.model.learn(train_data)

    def _get_shape(self, prm, in_shape, out_shape):
        self._set_model(get_shape(self, prm, in_shape, out_shape))
        return self.model.to(self.device).parameters()

    def get_output_dim(self):
        return self.model.classifier.in_features

    def get_parameter_count(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def get_parameter_total_size(self):
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()

    def parameters(self):
        return self.model.parameters()

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)

    def get_trainable_parameters(self):
        return self.model.parameters()

    def _get_trainable_parameters(self):
        return self.model.parameters()

    def to(self, device):
        self._set_device(device)
        self.model.to(device)
        return self

    def cuda(self):
        return self.to(torch.device('cuda'))

    def cpu(self):
        return self.to(torch.device('cpu'))