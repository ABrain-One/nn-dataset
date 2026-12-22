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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

limits = 500000  # params
in_shape = (3, 32, 32)  # (C, H, W) channels-first
out_shape = (10,)

def check_shape(input_shape):
    with torch.no_grad():
        net = Net(in_shape, out_shape, None, torch.device('cpu'))
        total_params = sum(p.numel() for p in net.parameters())
        dummy_input = torch.randn(*input_shape)
        outputs = net(dummy_input)
        out_size = outputs.shape[1]
    return total_params <= limits, out_size

def train_func(prm):
    success, _ = check_shape((1, *in_shape[1:]))
    if not success:
        return None
    net = Net(in_shape, out_shape, prm, torch.device('cpu'))
    return net

def get_epoch_loss(net, valid_data, prm):
    net.train_setup(prm)
    criterion = nn.CrossEntropyLoss()
    for data, target in valid_data:
        data, target = data.to(net.device), target.to(net.device)
        net.optimizer.zero_grad()
        outputs = net(data)
        loss = criterion(outputs, target)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        net.optimizer.step()
    return loss.item()

def target():
    prm = {'lr': 0.01, 'momentum': 0.9}
    in_shape = (3, 32, 32)  # (C, H, W) channels-first
    out_shape = (10,)
    limit_param, _ = check_shape((1, *in_shape[1:]))
    if not limit_param:
        return None
    for epoch in range(10):
        loss = get_epoch_loss(train_func(prm), valid_data, prm)
        print(f"Epoch {epoch + 1}, Loss: {loss:.4f}")
    return net.state_dict()