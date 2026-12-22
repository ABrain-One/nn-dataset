import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks):
        layers = [
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )
        ]
        for _ in range(blocks):
            layers.append(
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_shape(in_shape):
    return len(in_shape) == 4 and in_shape[1] == 3

def get_equivalent_channels(in_channels):
    return in_channels if isinstance(in_channels, int) else in_channels[0]

def get_num_classes(out_shape):
    return out_shape[0]

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def prune_channels(in_channels, out_channels):
    if isinstance(in_channels, list):
        in_channels = in_channels[0]
    if isinstance(out_channels, list):
        out_channels = out_channels[0]
    return min(in_channels, out_channels)

def get_model(in_shape, out_shape, prm):
    in_channels = get_equivalent_channels(in_shape[1])
    num_classes = get_num_classes(out_shape)
    device = get_device()
    in_channels = prune_channels(in_shape[1], in_channels)
    model = Net(in_shape, out_shape, prm, device)
    return model, model.count_params()

def get_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def get_equivalent_channels(in_channels):
    return in_channels if isinstance(in_channels, int) else in_channels[0]

def get_num_classes(out_shape):
    return out_shape[0]

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def prune_channels(in_channels, out_channels):
    if isinstance(in_channels, list):
        in_channels = in_channels[0]
    if isinstance(out_channels, list):
        out_channels = out_channels[0]
    return min(in_channels, out_channels)

def get_model(in_shape, out_shape, prm):
    in_channels = get_equivalent_channels(in_shape[1])
    num_classes = get_num_classes(out_shape)
    device = get_device()
    in_channels = prune_channels(in_shape[1], in_channels)
    model = Net(in_shape, out_shape, prm, device)
    return model, model.count_params()

def get_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)