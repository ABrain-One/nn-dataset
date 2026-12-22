import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InplaceABN(nn.Module):
    """ Inplace Activated BatchNorm"""

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, activation_fn='relu',
                 inplace=True, activation_params=None):
        """ BatchNorm2d with activation.

        :param num_features:
        :param eps:
        :param momentum:
        :param affine:
        :param activation_fn:
        :param inplace:
        :param activation_params:
        """
        super(InplaceABN, self).__init__()
        self.bn = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum, affine=affine)
        if activation_fn:
            activation_params = activation_params or {}
            if activation_fn.lower() == 'relu':
                self.act = nn.ReLU(inplace=inplace, **activation_params)
            elif activation_fn.lower() == 'leakyrelu':
                self.act = nn.LeakyReLU(negative_slope=0.1, inplace=inplace, **activation_params)
            else:
                raise ValueError("Activation function {} not supported".format(activation_fn))
        else:
            self.act = None

    def forward(self, x):
        if self.act is not None:
            return self.act(self.bn(x))
        else:
            return self.bn(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1, bias=False),
            InplaceABN(32, activation_fn='leakyrelu', inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            InplaceABN(32, activation_fn='leakyrelu', inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            InplaceABN(64, activation_fn='leakyrelu', inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            InplaceABN(128, activation_fn='leakyrelu', inplace=True),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))
        self.init_weights()
        self.scale = prm.get('scale', 1.0)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, InplaceABN):
                nn.init.constant_(m.bn.weight, 1)
                nn.init.constant_(m.bn.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'] * self.scale, momentum=prm['momentum'])

    def learn(self, data_roll):
        self.train()
        for data, target in data_roll:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self.forward(data)
            loss = self.criteria(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()