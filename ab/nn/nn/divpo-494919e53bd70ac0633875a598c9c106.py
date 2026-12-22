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
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

def check_shape(prm):
    return "in_shape" in prm and len(prm["in_shape"]) == 4

def get_unique_name():
    return "Net_edge_friendly"

def get_best_hyperparams(prm):
    return {"lr": 0.01, "momentum": 0.9}

def train_setup(net, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.train_setup(prm)
    net.to(device)
    return net, device

def learn(net, train_data, prm):
    net.learn(train_data)

def generate_model(in_shape, out_shape, prm):
    if not check_shape(prm):
        raise ValueError("Expected in_shape parameter in prm")
    prm["weight_decay"] = 0.0005
    best_hp = get_best_hyperparams(prm)
    model_name = get_unique_name()
    model_class_name = model_name.split("_")[-1]
    model_class = type(model_class_name, (Net,), {"supported_hyperparameters": supported_hyperparameters})
    model = model_class(in_shape, out_shape, best_hp, device=torch.device("cpu"))
    model.set_class_name(model_class_name)
    return model

def get_class_name(cls_inst):
    return cls_inst.__class__.__name__

def add_hyperparameter(cls_inst, hp_name, hp_value):
    setattr(cls_inst, hp_name, hp_value)

def set_class_name(cls_inst, class_name):
    cls_inst.__class__.__name__ = class_name
    add_hyperparameter(cls_inst, "class_name", class_name)

Net.set_class_name = classmethod(set_class_name)
Net.add_hyperparameter = classmethod(add_hyperparameter)

def target_class_to_train():
    return Net

def create_model(in_shape, out_shape, prm):
    return generate_model(in_shape, out_shape, prm)

def get_edge_friendly_hyperparameters():
    return {"lr": 0.001, "momentum": 0.99}

def train_setup(net, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    edge_prm = {"lr": 0.001, "momentum": 0.99}
    net.train_setup(edge_prm)
    net.to(device)
    return net, device

def train_setup(net, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    edge_prm = {"lr": 0.001, "momentum": 0.99}
    net.train_setup(edge_prm)
    net.to(device)
    return net, device

def train_setup(net, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    edge_prm = {"lr": 0.001, "momentum": 0.99}
    net.train_setup(edge_prm)
    net.to(device)
    return net, device

def train_setup(net, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    edge_prm = {"lr": 0.001, "momentum": 0.99}
    net.train_setup(edge_prm)
    net.to(device)
    return net, device

def train_setup(net, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")