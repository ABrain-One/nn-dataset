import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """ Depthwise convolution + Pointwise convolution (no expansion) """

    def __init__(self, in_planes, out_planes, stride=1, conv_kernels=[3, 3, 3, 3], act='relu'):
        super(Block, self).__init__()
        m = [nn.Conv2d(in_planes, in_planes, kernel_size=k, stride=stride, padding=k//2, groups=in_planes, bias=False) for k in conv_kernels]
        m.append(nn.BatchNorm2d(in_planes))
        m.append(nn.ReLU(inplace=True) if act == 'relu' else nn.Identity())
        self.conv = nn.Sequential(*m)

        # pointwise convolution
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU(inplace=True) if act == 'relu' else nn.Identity()
        )

    def forward(self, x):
        out = self.conv(x)
        out = self.pointwise(out)
        return out


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, stride=1, conv_kernels=[3, 3, 3, 3], act='relu'),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, stride=1, conv_kernels=[3, 3, 3, 3], act='relu'),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, stride=1, conv_kernels=[3, 3, 3, 3], act='relu'),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, stride=1, conv_kernels=[3, 3, 3, 3], act='relu'),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, int(out_shape[0])),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.02),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()