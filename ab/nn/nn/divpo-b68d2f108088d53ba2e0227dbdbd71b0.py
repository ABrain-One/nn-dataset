import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio, norm_layer=nn.BatchNorm2d):
        super(Block, self).__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = int(round(in_channels * expand_ratio))
        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False))
            layers.append(norm_layer(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, padding, groups=hidden_dim, bias=False),
            norm_layer(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            norm_layer(out_channels)
        ])
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        identity = x
        out = self.layers(x)
        if self.use_res_connect:
            out += identity
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        stem_channels = 32
        
        self.conv_stem = nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=2, padding=1)
        self.act = nn.ReLU6(inplace=True)
        self.norm = nn.BatchNorm2d(stem_channels)
        
        self.blocks = nn.Sequential(
            Block(stem_channels, 64, kernel_size=3, stride=2, padding=1, expand_ratio=1),
            Block(64, 96, kernel_size=3, stride=2, padding=1, expand_ratio=6),
            Block(96, 128, kernel_size=3, stride=2, padding=1, expand_ratio=6),
            Block(128, 128, kernel_size=3, stride=1, padding=1, expand_ratio=6),
            Block(128, 256, kernel_size=3, stride=2, padding=1, expand_ratio=6),
            Block(256, 256, kernel_size=3, stride=1, padding=1, expand_ratio=6),
            Block(256, 256, kernel_size=3, stride=1, padding=1, expand_ratio=6),
            Block(256, 512, kernel_size=3, stride=2, padding=1, expand_ratio=6),
            Block(512, 512, kernel_size=3, stride=1, padding=1, expand_ratio=6)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)
        
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.act(x)
        x = self.norm(x)
        x = self.blocks(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()