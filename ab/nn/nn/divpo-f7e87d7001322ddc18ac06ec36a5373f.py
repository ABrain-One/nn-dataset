import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 2, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

def init_train_settings(prm):
    prm_copy = prm.copy()
    prm_copy['lr'] = prm_copy.get('lr', 0.01)
    prm_copy['momentum'] = prm_copy.get('momentum', 0.9)
    prm_copy['weight_decay'] = prm_copy.get('weight_decay', 0.0005)
    return prm_copy

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def train_setup(self, prm):
    prm = init_train_settings(prm)
    self.optimizer = torch.optim.SGD(
        self.parameters(),
        lr=get_learning_rate(prm),
        momentum=prm['momentum'],
        weight_decay=prm.get('weight_decay', 0.0)
    )
    self.criteria = (nn.CrossEntropyLoss().to(self.device),)

def train_loop(self, train_data):
    self.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        self.optimizer.zero_grad()
        outputs = self(inputs)
        loss = self.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 3)
        self.optimizer.step()

def learn(self, train_data):
    self.train_setup(self.prm)
    self.train_loop(train_data)

def get_model(self):
    return Net(
        in_shape=(3, 32, 32),
        out_shape=(10,),
        prm={'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005},
        device=self.device
    )

def train_setup_edge(self):
    self.prm_edge = self.prm.copy()
    self.prm_edge['lr'] = self.prm_edge.get('lr', 0.001)
    self.prm_edge['momentum'] = self.prm_edge.get('momentum', 0.9)
    self.prm_edge['weight_decay'] = self.prm_edge.get('weight_decay', 0.0)
    self.model = self.get_model()
    self.model.train_setup(self.prm_edge)

def train(self, train_data):
    self.model = self.get_model()
    self.train_setup_edge()
    self.train_loop(train_data)
    self.model.to(self.device)

def __next__(self):
    return self

def __iter__(self):
    return self

class DataIterator:
    def __init__(self, dataset):
        self.dataset = dataset
        self.index = 0

    def __next__(self):
        if self.index >= len(self.dataset):
            raise StopIteration
        data = self.dataset[self.index]
        self.index += 1
        return data

    def __iter__(self):
        return self

class Trainer:
    def __init__(self, model, train_data, prm):
        self.model = model
        self.train_data = train_data
        self.prm = prm
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def train(self):
        self.model.train()
        self.model.train_setup(self.prm)
        data_iterator = DataIterator(self.train_data)
        for inputs, labels in data_iterator:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.model.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.model.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 3)
            self.model.optimizer.step()

def train_edge(self):
    self.train_setup_edge()
    self.train_loop(self.train_data)
    self.model.to(self.device)

def train_loop(self, train_data):
    self.train()
    data_iterator = DataIterator(train_data)
    for inputs, labels in data_iterator:
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        self.optimizer.zero_grad()
        outputs = self(inputs)