import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            ConvBNReLU(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBNReLU(32, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBNReLU(64, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def prm_sanity(prm):
    prm = {k: v for k, v in prm.items() if k in supported_hyperparameters()}
    prm['momentum'] = max(0.01, min(0.999, prm.get('momentum', 0.9)))
    return prm

def get_best_hyperparams():
    return {'lr': 0.03, 'momentum': 0.87}

def train_setup(self, prm):
    prm = prm_sanity(prm)
    self.net = Net(
        in_shape=(3, 32, 32),
        out_shape=(10,),
        prm=prm,
        device=self.device
    )
    self.best_acc1 = 0.0

def learn(self, train_data):
    self.net.train_setup(prm=get_best_hyperparams())
    self.net.to(self.device)
    self.criterion = nn.CrossEntropyLoss().to(self.device)
    self.optimizer = torch.optim.SGD(
        self.net.parameters(),
        lr=get_best_hyperparams()['lr'],
        momentum=get_best_hyperparams()['momentum']
    )

    for epoch in range(self.epochs):
        self.net.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.net(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            if self.do_validation:
                self.net.eval()
                with torch.no_grad():
                    correct = 0
                    total = 0
                    for val_inputs, val_labels in self.val_loader:
                        val_inputs, val_labels = val_inputs.to(self.device), val_labels.to(self.device)
                        val_outputs = self.net(val_inputs)
                        _, predicted = torch.max(val_outputs.data, 1)
                        total += labels.size(0)
                        correct += (predicted == labels).sum().item()

                    acc1 = 100 * correct / total
                    if acc1 > self.best_acc1:
                        self.best_acc1 = acc1
                        self.best_model_wts = self.net.state_dict()

    self.net.load_state_dict(self.best_model_wts)
    return self.net, self.best_acc1

def get_model(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

def check_shapes(in_shape, out_shape):
    return in_shape[1] == 3 and out_shape[0] == 10

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def validate_hyperparameters(prm):
    for hp_name in prm:
        assert hp_name in supported_hyperparameters(), f"Unknown hyperparameter: {hp_name}"

def train_setup(self, prm):
    validate_hyperparameters(prm)
    self.net = Net(
        in_shape=(3, 32, 32),
        out_shape=(10,),
        prm=prm,
        device=self.device
    )
    self.best_acc1 = 0.0

def learn(self, train_data):
    self.net.train_setup(prm=prm)
    self.net.to(self.device)
    self.criterion = nn.CrossEntropyLoss().to(self.device)
    self.optimizer = torch.optim.SGD(
        self.net.parameters(),
        lr=prm['lr'],
        momentum=prm['momentum']
    )

    for epoch in range(self.epochs):
        self.net.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.net(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            if self.do_validation:
                self.net.eval()
                with torch.no_grad():
                    correct = 0
                    total = 0
                    for val_inputs, val_labels in self.val_loader:
                        val_inputs, val_labels = val_inputs.to(self.device), val_labels.to(self.device)
                        val_outputs = self.net(val_inputs)
                        _, predicted = torch.max(val_outputs.data, 1)
                        total += labels.size(0)
                        correct += (predicted == labels).sum().item()

                    acc1 = 100 * correct / total
                    if acc1 > self.best_acc1:
                        self.best_acc1 = acc1