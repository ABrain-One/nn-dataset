import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.expand_ratio = expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = in_channels * expand_ratio
        
        self.ops = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
    def forward(self, x):
        return x + self.ops(x) if self.use_res_connect else self.ops(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]
        self.num_classes = num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.layers = nn.Sequential(
            Block(32, 16, stride=1, expand_ratio=1),
            nn.Sequential(
                Block(16, 24, stride=2, expand_ratio=4),
                Block(24, 24, stride=1, expand_ratio=4)
            ),
            nn.Sequential(
                Block(24, 40, stride=2, expand_ratio=4),
                Block(40, 40, stride=1, expand_ratio=4),
                Block(40, 40, stride=1, expand_ratio=4)
            ),
            nn.Sequential(
                Block(40, 80, stride=2, expand_ratio=4),
                Block(80, 80, stride=1, expand_ratio=4),
                Block(80, 80, stride=1, expand_ratio=4),
                Block(80, 80, stride=1, expand_ratio=4)
            ),
            nn.Sequential(
                Block(80, 96, stride=1, expand_ratio=6),
                Block(96, 96, stride=1, expand_ratio=6)
            ),
            Block(96, 112, stride=2, expand_ratio=6),
            nn.Sequential(
                Block(112, 160, stride=1, expand_ratio=6),
                Block(160, 160, stride=1, expand_ratio=6),
                Block(160, 160, stride=1, expand_ratio=6),
                Block(160, 160, stride=1, expand_ratio=6),
                Block(160, 160, stride=1, expand_ratio=6)
            ),
            Block(160, 320, stride=1, expand_ratio=6),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(320, 1280, kernel_size=1, bias=False)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1280, num_classes)
        nn.init.kaiming_normal_(self.classifier.weight)
        nn.init.constant_(self.classifier.bias, 0)
        
        self._initialize_weights()
        self.train_setup(prm)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.relu(x)
        x = self.max_pool(x)
        x = self.layers(x)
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