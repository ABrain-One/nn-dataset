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
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_input_shape(prm):
    batch_size = prm.get('batch_size', 32)
    channels = prm.get('channels', 3)
    height = prm.get('height', 32)
    width = prm.get('width', 32)
    return (batch_size, channels, height, width)

def train_setup(net, prm):
    in_shape = get_input_shape(prm)
    device = torch.device('cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def learn(net, train_data, prm):
    in_shape = get_input_shape(prm)
    device = torch.device('cpu')
    net.learn(train_data)
    return count_params(net)

def run(prm, net):
    in_shape = get_input_shape(prm)
    out_shape = (prm.get('out_classes', 10),)
    device = torch.device('cpu')
    if net is None:
        net = Net(in_shape, out_shape, prm, device)
    net = net.to(device)
    train_data = torch.utils.data.DataLoader(torch.rand(*in_shape, device=device), batch_size=prm.get('batch_size', 32), shuffle=True)
    return learn(net, train_data, prm)