import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        raise NotImplementedError

class DepthwiseBlock(Block):
    def __init__(self, in_channels, out_channels, stride=1, groups=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels*groups, 3, padding=1, stride=stride, groups=in_channels*groups)
        self.pointwise = nn.Conv2d(in_channels*groups, out_channels, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class DepthwiseSeparableConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, stride=1, groups=1):
        super().__init__(
            DepthwiseBlock(in_channels, out_channels, stride, groups),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(32, 32, stride=2),
            DepthwiseSeparableConv(32, 64, stride=2),
            DepthwiseSeparableConv(64, 128, stride=2),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.0))
        )
        self.classifier = nn.Linear(512, out_shape[0])
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
        self.to(self.device)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, DepthwiseBlock):
                m.init_weight()

# Dummy shape generator that follows the edge case pattern
def generate_shape(num_features, label):
    if label % 2 == 0:
        # (B, C, H, W) pattern for CIFAR-10
        return [(num_features, 32, 32) for _ in range(num_features)]
    else:
        # (C, H, W) pattern for edge case
        return [(32, 32, 32) for _ in range(num_features)]

class Test_Net:
    def setup(self):
        self.net = Net(generate_shape(3, 0), (10,), {'lr': 0.001, 'momentum': 0.9}, torch.device('cpu'))

    def teardown(self):
        if next((p for n, p in self.net.named_parameters() if n == 'weight' and 'weight_norm' in p), None):
            raise TypeError('weight_norm found in weights')

    def test_forward_valid(self):
        input_ = torch.rand(4, 32, 32, 32)
        self.net.forward(input_)

    def test_weight_init(self):
        assert self.net.features[0].weight.sum().abs() > 0