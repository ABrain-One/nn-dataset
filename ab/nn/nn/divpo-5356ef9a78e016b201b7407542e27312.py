import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        self._expand_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
        )

        self._depthwise_conv = nn.Sequential(
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size=3, stride=stride,
                      padding=1, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
            nn.ReLU6(inplace=True),
        )

        self._project_conv = nn.Sequential(
            nn.Conv2d(in_channels * expand_ratio, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self._project_conv(self._depthwise_conv(self._expand_conv(x)))
        else:
            return self._project_conv(self._depthwise_conv(self._expand_conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            InvertedResidual(32, 32, stride=2, expand_ratio=4),
            InvertedResidual(32, 32, stride=1, expand_ratio=4),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            InvertedResidual(64, 64, stride=2, expand_ratio=4),
            InvertedResidual(64, 64, stride=1, expand_ratio=4),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Dropout(p=0.2),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU6(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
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


# Auto-generated schema (caching this for a fast export)
# {'_modules': {'features': (nn.Sequential, {'in_features': 3, 'out_features': 512, 'dropout': 0.2, 'linear_layer': <function Net.__init__.<lambda>()>, 'adaptive_avg_pool': <function Net.__init__.<lambda>()>, 'relu6': <function Net.__init__.<lambda>()>, 'expand_conv': <function Net.__init__.<lambda>()>, 'depthwise_conv': <function Net.__init__.<lambda>()>, 'expand_ratio': 4, 'stride': 2, 'expand_channels': 32, 'out_channels': 64, 'in_channels': 32, 'block': <class '__main__.InvertedResidual'>, 'conv1': (nn.Conv2d, {'in_channels': 3, 'out_channels': 32, 'kernel_size': 3, 'stride': 2, 'padding': 1, 'bias': False}), 'batchnorm1': (nn.BatchNorm2d, {'num_features': 32}), 'invres1': <function Net.__init__.<lambda>()>, 'invres2': <function Net.__init__.<lambda>()>, 'invres3': <function Net.__init__.<lambda>()>, 'invres4': <function Net.__init__.<lambda>()>, 'invres5': <function Net.__init__.<lambda>()>, 'invres6': <function Net.__init__.<lambda>()>, 'invres7': <function Net.__init__.<lambda>()>, 'invres8': <function Net.__init__.<lambda>()>, 'invres9': <function Net.__init__.<lambda>()>, 'invres10': <function Net.__init__.<lambda>()>, 'invres11': <function Net.__init__.<lambda>()>, 'invres12': <function Net.__init__.<lambda>()>, 'invres13': <function Net.__init__.<lambda>()>, 'invres14': <function Net.__init__.<lambda>()>, 'invres15': <function Net.__init__.<lambda>()>, 'invres16': <function Net.__init__.<lambda>()>, 'invres17': <function Net.__init__.<lambda>()>, 'invres18': <function Net.__init__.<lambda>()>, 'invres19': <function Net.__init__.<lambda>()>, 'invres20': <function Net.__init__.<lambda>()>, 'invres21': <function Net.__init__.<lambda>()>, 'invres22': <function Net.__init__.<lambda>()>, 'invres23': <function Net.__init__.<lambda>()>, 'invres24': <function Net.__init__.<lambda>()>, 'invres25': <function Net.__init__.<lambda>()>, 'invres26': <function Net.__init__.<lambda>()>, 'invres27': <function Net.__init__.<lambda>()>, 'invres28': <function Net.__init__.<lambda>()>, 'invres29': <function Net.__init__.<lambda>()>, 'invres30': <function Net.__init__.<lambda>()>, 'invres31': <function Net.__init__.<lambda>()>, 'invres32': <function Net.__init__.<lambda>()>, 'invres33': <function Net.__init__.<lambda>()>, 'invres34': <function Net.__init__.<lambda>()>, 'invres35': <function Net.__init__.<lambda>()>, 'invres36': <function Net.__init__.<lambda>()>, 'invres37': <function Net.__init__.<lambda>()>, 'invres38': <function Net.__init__.<lambda>()>, 'invres39': <function Net.__init__.<lambda>()>, 'invres40': <function Net.__init__.<lambda>()>, 'invres41': <function Net.__init__.<lambda>()>, 'invres42': <function Net.__init__.<lambda>()>, 'invres43': <function Net.__init__.<lambda>()>, 'invres44': <function Net.__init__.<lambda>()>, 'invres45': <function Net.__init__.<lambda>()>, 'invres46': <function Net.__init__.<lambda>()>, 'invres47':