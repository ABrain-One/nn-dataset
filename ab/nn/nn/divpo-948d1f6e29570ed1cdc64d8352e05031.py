import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(dataset):
    # Use dataset[0][0] for (3, 32, 32) or dataset[0][1] for (32, 32, 3) as per channels-first/last convention
    return next(iter(dataset))[0].shape

def construct_model(in_shape, out_shape, prm):
    total_params = 0
    while total_params <= 500000:
        net_shape = {3, 4, 5}  # channels-last: {3, 5} or channels-first: {4, 5}
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        prm = {'channels_first': in_channels in net_shape}  # edge-friendly channels-first for fast convolutions
        net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
        total_params = net.count_params()
        if total_params <= 500000:
            raise ValueError(f"Model parameters ({total_params}) exceed the limit.")
        return net
    raise ValueError("Could not find a model within the parameter limit.")

def run_training(dataset, prm):
    in_shape = get_input_shape(dataset)
    prm['channels_first'] = len(in_shape) == 4  # channels-first for edge-friendly convolutions
    net = construct_model(in_shape, out_shape=dataset.dataset.classes, prm=prm)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_data, _ = dataset
    return net, train_data, train_setup(net, prm)