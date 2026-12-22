import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1,bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self._features = nn.Sequential(*[
                                           nn.Conv2d(128, 192, kernel_size=1, bias=False),
                                           nn.ReLU(True),
                                           nn.Conv2d(192, 192, kernel_size=3, stride=2, padding=1, bias=False),
                                           nn.ReLU(True),
                                           nn.MaxPool2d(kernel_size=3, stride=2, padding=0),
                                           nn.LocalResponseNorm(4, alpha=1e-4, beta=0.75),
                                           nn.Dropout(p=0.5)
                                          ])
        self._global_features = nn.Sequential(*[
                                           nn.Conv2d(192, 384, kernel_size=3, stride=1, padding=1, bias=False),
                                           nn.ReLU(True),
                                           nn.LocalResponseNorm(4, alpha=1e-4, beta=0.75),
                                           nn.Dropout(p=0.5)
                                          ])
        self._classification = nn.Linear(384, out_shape[0])

        self.classifier = nn.Linear(64, out_shape[0])
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.num_classes = num_classes
        self.device = device
        self.prm = prm

    def set_mode(self, mode):
        if mode == 'train':
            self.train()
        elif mode == 'eval':
            self.eval()

    def _make_layer(self, in_channels, out_channels,blocks):
        layer = []
        layer.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False))
        layer.append(nn.BatchNorm2d(out_channels))
        layer.append(nn.ReLU(inplace=True))
        layerappend=nn.Dropout()
        for _ in range(1,blocks):
            layer.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False))
            layer.append(nn.BatchNorm2d(out_channels))
            layer.append(nn.ReLU(inplace=True))
            layer.append(layerappend)
        return nn.Sequential(*layer)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = self._features(x)
        x = self._global_features(x)
        f = x.view(x.size(0), -1)
        x = self._classification(f)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()