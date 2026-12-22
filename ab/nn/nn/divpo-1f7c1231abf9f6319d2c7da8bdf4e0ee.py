import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels
        
        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        identity = x
        out = self.layers(x)
        if self.use_res_connect:
            out += identity
        return nn.functional.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.norm = nn.BatchNorm2d(32)
        self.act_norm = nn_relu = nn.functional.relu
        self._feature_info = []
        self.feature_info = [] 
        self.features = nn.Sequential()
        self.features.add_module('conv_stem', self.stem)
        self.features.add_module('act', self.act)
        self.features.add_module('norm', self.norm)
        self.feature_info += [dict(num_chs=32, reduction=2, module='norm')]
        self.features.add_module('block1', Block(32, 96, stride=2, expand_ratio=3))
        self.feature_info += [dict(num_chs=96, reduction=4, module='block1')]
        self.features.add_module('block2', Block(96, 176, stride=2, expand_ratio=6))
        self.feature_info += [dict(num_chs=176, reduction=8, module='block2')]
        self.features.add_module('block3', Block(176, 352, stride=2, expand_ratio=6))
        self.feature_info += [dict(num_chs=352, reduction=16, module='block3')]
        self.features.add_module('block4', Block(352, 728, stride=1, expand_ratio=6))
        self.feature_info += [dict(num_chs=728, reduction=16, module='block4')]
        self.features.add_module('block5', Block(728, 1024, stride=2, expand_ratio=9))
        self.feature_info += [dict(num_chs=1024, reduction=32, module='block5')]
        x = nn.AdaptiveAvgPool2d((1, 1))
        self.num_features = 1024
        self.avgpool = x
        self.classifier = nn.Linear(self.num_features, num_classes)

    def forward(self, x):
        x = self.features(x)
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