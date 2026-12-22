import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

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
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_dropout_prob(self):
        return self.classifier[0].p

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

    def get_momentum(self, prm):
        return prm.get('momentum', 0.9)

    def get_weight_decay(self, prm):
        return prm.get('weight_decay', 0.0005)

def check_train_shape(train_shape):
    return train_shape is None or len(train_shape) == 4

def check_param_limit(net, prm):
    return net.count_params() <= 500000

def train_shape_infer(in_shape, prm, device):
    return in_shape

def generate_network(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Net(in_shape, out_shape, prm, device)
    prm_copy = prm.copy()
    prm_copy.setdefault('lr', 0.01)
    prm_copy.setdefault('momentum', 0.9)
    net.train_setup(prm_copy)
    train_shape = (None if prm.get('dropout', 0.0) > 0.0 else in_shape)
    return net, prm, train_shape_infer(train_shape, prm, device)

def get_best_hyperparameters(train_data):
    prm = {'lr': 0.01, 'momentum': 0.9}
    return prm