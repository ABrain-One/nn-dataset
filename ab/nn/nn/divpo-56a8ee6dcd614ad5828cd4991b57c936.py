import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Depthwise Separable Conv + BatchNorm + Actication """

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False)
        self.conv2 = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return self.bn(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (6, 6))
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def __repr__(self):
        return f"{self.__class__.__name__}(in_channels={self.in_channels}, out_channels={self.out_channels}, num_classes={self.num_classes})"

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

    def supported_hyperparameters():
        return {'lr', 'momentum'}

# Edge-friendly latency target (suggested value).