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
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(4096, num_classes)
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
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def check_shape(prm):
    return [3, 32, 32]

def get_lr(prm):
    return prm.get('lr', 0.01)

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    return net, device

def get_memory_breakpoint():
    return 500000

def get_latency_breakpoint():
    return 0.5

def get_best_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0001}

def get_edge_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_best_channels():
    return [16, 32, 64, 128, 256, 512]

def get_edge_channels():
    return [8, 16, 32, 64, 128, 256]

def get_best_activations():
    return ['relu', 'leaky_relu', 'selu']

def get_edge_activations():
    return ['relu', 'leaky_relu']

def get_best_pooling():
    return ['maxpool', 'avgpool']

def get_edge_pooling():
    return ['maxpool', 'avgpool']

def get_best_dropout():
    return 0.5

def get_edge_dropout():
    return 0.2

def get_best_batch_norm():
    return True

def get_edge_batch_norm():
    return False

def get_best_init():
    return 'kaiming_normal_'

def get_edge_init():
    return 'kaiming_normal_'