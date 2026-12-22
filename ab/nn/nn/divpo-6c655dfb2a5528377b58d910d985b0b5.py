import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.in_channels = in_channels
        self.learning_rate = prm['lr'] if 'lr' in prm else 0.01
        self.momentum = prm['momentum'] if 'momentum' in prm else 0.9
        self.dropout_prob = prm.get('dropout', 0.3)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_prob),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_structure(self):
        return [('features', self.features), ('classifier', self.classifier)]

    def get_output_shape(self):
        return tuple(self.classifier[-1].out_features)

    def get_hyperparameters(self):
        return {'lr': self.learning_rate, 'momentum': self.momentum}

    def get_loss_function(self):
        return self.criteria[0]

    def get_optimizer_and_lr(self, prm):
        lr = prm.get('lr', self.learning_rate)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=self.momentum)
        return self.optimizer, lr

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    return net, device, net.get_loss_function()

def get_input_specs(in_shape, num_classes):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    return in_channels, 32, 32  # output shape (in_channels, 32, 32)

def get_output_specs(out_shape):
    return out_shape

def count_params(net):
    return net.count_params()