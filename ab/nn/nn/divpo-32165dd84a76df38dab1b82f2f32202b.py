import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, norm_layer=nn.BatchNorm2d):
        super(Block, self).__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels
        
        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False))
            layers.append(norm_layer(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            norm_layer(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            norm_layer(out_channels)
        ])
        
        self.fuse = nn.Sequential(*layers)

    def forward(self, x):
        identity = x
        x = self.fuse(x)
        if self.use_res_connect:
            x += identity
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        stem_channels = 32
        self.conv_stem = nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(stem_channels)
        self.act1 = nn.ReLU6(inplace=True)
        self.blocks = nn.ModuleList([])
        self.blocks.append(
            Block(stem_channels, 16, stride=1, expand_ratio=1, norm_layer=nn.BatchNorm2d))
        self.blocks.extend([
            Block(16, 24, stride=2, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(24, 24, stride=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(24, 40, stride=2, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(40, 40, stride=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(40, 80, stride=2, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(80, 80, stride=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(80, 80, stride=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(80, 320, stride=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(320, 1120, stride=2, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(1120, 1120, stride=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(1120, 1920, stride=1, expand_ratio=6, norm_layer=nn.BatchNorm2d),
            Block(1920, num_classes, stride=1, expand_ratio=6, norm_layer=nn.Identity)])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(num_classes, num_classes)
        self._initialize_weights()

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

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.bn1(x)
        x = self.act1(x)
        for block in self.blocks:
            x = block(x)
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
            self.optimizer.step()