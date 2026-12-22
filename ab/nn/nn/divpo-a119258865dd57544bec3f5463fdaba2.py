import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, groups=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = nn.Sequential(
            Block(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1),
            Block(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.features = nn.Sequential(
            Block(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            Block(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            Block(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1),
            Block(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __limit_params__(self):
        total_params = sum(p.numel() for p in self.parameters())
        while total_params > 500000:
            for child_name, child_module in reversed(self.features.named_children()):
                if child_name == '0' or child_name == '3':
                    for param in child_module.parameters():
                        if param.requires_grad:
                            if param.data.numel() > 1:
                                param.data.div_(2)
                if total_params > 500000:
                    break
            total_params = sum(p.numel() for p in self.parameters())

    def __get_name_suffix__(self):
        return 'slim_' + next((n for n in ['0', '1', '2', '3'] if hasattr(self.features, n)), None)

    def __str__(self):
        cls_name = self.__class__.__name__
        if 'Block' in cls_name:
            return cls_name
        name_suffix = self.__get_name_suffix__()
        return '{}(in_channels={}, out_channels={}, groups={}, blocks_{})'.format(
            cls_name, 32 if name_suffix == '0' else 64, 64 if name_suffix == '0' else 128,
            32 if name_suffix == '0' else 64, name_suffix
        )

    def __repr__(self):
        return self.__str__()

def create_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    model.train_setup(prm)
    model.__limit_params__()
    return model