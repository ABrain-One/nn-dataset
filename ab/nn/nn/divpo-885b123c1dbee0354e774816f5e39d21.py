import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Depthwise separable block w/ optional squeeze-excite (SE) """

    def __init__(self, in_ch, se_ratio=None, act_layer=nn.ReLU, drop_p=0., drop_block=False):
        super().__init__()
        self.dwconv = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch)
        self.bn = nn.BatchNorm2d(in_ch)
        self.act = act_layer(inplace=True)

        if se_ratio:
            assert 0 < se_ratio <= 1, 'SE ratio must be between 0 and 1, actual: {}'.format(se_ratio)
            num_squeezed_ch = max(1, round(in_ch * se_ratio))
            self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                    nn.Conv2d(in_ch, num_squeezed_ch, 1),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(num_squeezed_ch, in_ch, 1),
                                    nn.Sigmoid())
        else:
            self.se = nn.Identity()

        self.drop_block = drop_block
        if drop_block:
            self.dropout = nn.Dropout2d(p=drop_p)

    def forward(self, x):
        x = self.dwconv(x)
        x = self.bn(x)
        x = self.act(x)
        x = x * self.se(x)
        if self.drop_block:
            x = self.dropout(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, se_ratio=0.25),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, se_ratio=0.25),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, se_ratio=0.25),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, se_ratio=0.25),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, se_ratio=0.25),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d(6),
        )
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.stem(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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

    def __repr__(self):
        return f'Net (equiv. channels: {self.equiv_channels})'