import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                ConvNormAct(in_channels, in_channels * expand_ratio, kernel_size=1, stride=1, padding=0, groups=1, act_layer=nn.ReLU6)
            )
        layers.extend([
            ConvNormAct(in_channels * expand_ratio, out_channels, kernel_size=3, stride=stride, padding=1, groups=1, act_layer=nn.ReLU6),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.1, eps=1e-3, affine=True),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class ConvNormAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, act_layer):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, momentum=0.1, eps=1e-3, affine=True)
        self.act = act_layer()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.entry_flow = nn.Sequential(
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 32, 1, 1),
        )
        self.conv1 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])

        self._set_hyper(prm)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _set_hyper(self, prm):
        self.lr = prm['lr']
        self.momentum = prm['momentum']
        self.dropout = prm.get('dropout', 0)
        self.weight_decay = prm.get('weight_decay', 0)

    def forward(self, x):
        x = self.features(x)
        x = self.entry_flow(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.02),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0),
        )
        self.criterion = nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum', 'weight_decay', 'dropout'}

    def get_lr(self):
        for param_group in self.optimizer.param_groups:
            return param_group['lr']

    def set_lr(self, lr):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_momentum(self):
        return self.momentum

    def set_momentum(self, momentum):
        self.momentum = momentum
        for param_group in self.optimizer.param_groups:
            param_group['momentum'] = momentum

    def get_weight_decay(self):
        return self.weight_decay

    def set_weight_decay(self, weight_decay):
        self.weight_decay = weight_decay
        for param_group in self.optimizer.param_groups:
            param_group['weight_decay'] = weight_decay

    def get_dropout(self):
        return self.dropout

    def set_dropout(self, dropout):
        self.dropout = dropout
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = dropout