import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def init_weight(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, kernel_size=3):
        super().__init__()
        self.stride = stride
        hidden_channels = int(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels
        conv = []
        if expand_ratio != 1:
            conv.append(nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False))
            conv.append(nn.BatchNorm2d(hidden_channels))
            conv.append(nn.ReLU6(inplace=True))
        conv.append(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size,
                      stride, (kernel_size - 1) // 2, groups=hidden_channels, bias=False)
        )
        conv.append(nn.BatchNorm2d(hidden_channels))
        conv.append(nn.ReLU6(inplace=True))
        if expand_ratio != 1:
            conv.append(nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False))
            conv.append(nn.BatchNorm2d(out_channels))
            self.conv = nn.Sequential(*conv)
            self.act = nn.ReLU6(inplace=True)
        else:
            self.conv = conv[0]
        self.init_weight(self.conv)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        layers = [
            nn.Sequential(
                Block(in_channels, 32, expand_ratio=3, kernel_size=3),
                Block(32, 32, expand_ratio=6, kernel_size=5),
                nn.MaxPool2d(2, 2)
            ),
            Block(32, 64, 1, expand_ratio=4, kernel_size=3),
            nn.Sequential(
                Block(64, 64, 2, expand_ratio=4, kernel_size=3),
                Block(64, 128, 1, expand_ratio=3, kernel_size=3)
            ),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, num_classes)
        ]
        self.global_layers = nn.ModuleList(layers)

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

    def __forward__(self, x):
        for layer in self.global_layers:
            x = layer(x)
        return x

    def __forward_features__(self, x):
        return self.__forward__(x)

    def forward(self, x):
        x = self.__forward_features__(x)
        return x