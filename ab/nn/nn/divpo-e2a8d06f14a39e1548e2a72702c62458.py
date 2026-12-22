import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio, norm_layer=nn.BatchNorm2d):
        super(Block, self).__init__()
        self.expand_ratio = expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = int(round(in_channels * expand_ratio))
        
        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False))
            layers.append(norm_layer(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, padding, groups=hidden_dim, bias=False),
            norm_layer(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            norm_layer(out_channels)
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.relu = nn.ReLU(True)
        self.norm = nn.BatchNorm2d(32)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        
        features = [
            Block(32, 16, kernel_size=3, stride=1, padding=1, expand_ratio=1, norm_layer=nn.BatchNorm2d),
            Block(16, 24, kernel_size=3, stride=2, padding=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(24, 40, kernel_size=3, stride=2, padding=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(40, 80, kernel_size=3, stride=2, padding=1, expand_ratio=3, norm_layer=nn.BatchNorm2d),
            Block(80, 96, kernel_size=3, stride=1, padding=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(96, 112, kernel_size=3, stride=1, padding=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(112, 192, kernel_size=3, stride=2, padding=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(192, 320, kernel_size=3, stride=1, padding=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            nn.Conv2d(320, 1024, 1, 1, 0, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1)
        ]
        self.features = nn.Sequential(*features)
        self.classifier = nn.Linear(1024, num_classes)
        self._initialize_weights()

    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.norm(x)
        x = self.maxpool(x)
        x = self.features(x)
        x = self.classifier(x.squeeze(-1).squeeze(-1))
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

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