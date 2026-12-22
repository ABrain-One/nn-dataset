import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks (use block class below)
            Block(32, 32, 3, 1, 1, 1),
            Block(32, 64, 3, 2, 1, 2),
            Block(64, 64, 3, 1, 1, 1),
            Block(64, 128, 3, 2, 1, 2),
            Block(128, 128, 3, 1, 1, 1),
            Block(128, 256, 3, 2, 1, 2),
            Block(256, 256, 3, 1, 1, 1),
            # More blocks to reach parameter limit...
        )
        # Adaptive average pooling and fully connected layer for classification
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

# Calculate the number of parameters
def get_num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def count_params(model_info):
    model_type = model_info['type']
    prm = model_info['prm']
    in_shape = model_info['in_shape']
    out_shape = model_info['out_shape']
    device = torch.device('cpu')  # This should be a real device for a valid model

    class NetClass(Net):
        def __init__(self):
            super().__init__(in_shape, out_shape, prm, device)
            self._freeze()

        def train_setup(self, prm):
            pass

        def learn(self, train_data):
            pass

    net = NetClass()
    max_params = 500000
    actual_params = get_num_params(net)
    return actual_params <= max_params

def select_hyperparameters(hyper_space, prm):
    if 'lr' in hyper_space:
        prm['lr'] = hyper_space['lr']
    if 'momentum' in hyper_space:
        prm['momentum'] = hyper_space['momentum']
    return prm

def create_model(in_shape, out_shape, prm):
    device = torch.device('cpu')  # This should be a real device for a valid model
    prm = select_hyperparameters({'lr': 0.01, 'momentum': 0.9}, prm)
    net = Net(in_shape, out_shape, prm, device)
    param_count = get_num_params(net)
    return net, param_count