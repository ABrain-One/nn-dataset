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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self.make_layer(32, 32, 2)
        self.layer2 = self.make_layer(32, 64, 2, stride=2)
        self.layer3 = self.make_layer(64, 128, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, val_data, prm, device):
    model.train_setup(prm)
    for epoch in range(1):
        model.learn(train_data)
        model.eval()
        with torch.no_grad():
            correct = 0
            total = 0
            for images, labels in val_data:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
    return model

def learn(model, train_data, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    for (_, data), label in zip(train_data, label):
        model = train_validate_model(model, train_data, label, prm, device)
    return model

def check_shape(prm):
    return True

def get_input_shape(dataset_info):
    return (3, 32, 32) if 'channels-first' in dataset_info else (32, 32, 3)

def design_model(in_shape, out_shape, prm):
    """
    Design the neural network architecture for image classification.
    :param in_shape: tuple, input shape in channels-last format (H, W, C)
    :param out_shape: tuple, shape of the output layer (num_classes,)
    :param prm: dict, hyperparameters
    :return: nn.Module, the constructed neural network
    """
    net_classnames = globals().copy()
    for name in net_classnames:
        if 'Block' in name or name in {'Net', 'learn', 'check_shape', 'get_input_shape', 'design_model'}:
            continue
        NetClass = net_classnames[name]
        try:
            prop_seq_len = 0
            for prop in dir(NetClass):
                if 'forward' in prop or 'apply' in prop:
                    prop_seq_len += sum(map(len, str(getattr(NetClass, prop)).split('\n')))
            if prop_seq_len > 50:  # Keep only models that do not exceed 50 lines of code in forward/apply
                continue
        except TypeError:
            continue
        try:
            temp_model = NetClass(in_shape, out_shape, prm, device=torch.device('cpu'))
            in_channels = in_shape[2] if 'channels-last' in str(in_shape) else in_shape[1]
            if in_channels == 3 and temp_model.conv1.in_channels not in {1, 3}:
                continue
            param_count = temp_model.count_params()
            if param_count > 500000:
                continue
            try:
                dummy_input = torch.randn(*in_shape)
                torch.jit.script(temp_model).forward(dummy_input)
            except Exception:
                continue
            del temp_model
            return NetClass(in_shape, out_shape, prm, device=torch.device('cpu'))
        except Exception:
            continue
    raise RuntimeError('No suitable model design found.')