import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(inp * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

    def fuse_conv_bn_act(self, conv, bn, act):
        w = conv.weight
        if conv.bias is None:
            b = bn.bias
        else:
            b = conv.bias
        bn_rm = bn.running_mean
        bn_rv = bn.running_var
        bn_eps = bn.eps
        bn_std = (bn_rm ** 2 + bn_rv + bn_eps).sqrt()
        w.div_(bn_std.view(w.size(0), 1, 1, 1))
        if conv.bias is None:
            b.sub_(bn_rm).div_(bn_std)
        else:
            b.sub_(bn_rm).div_(bn_std)
        if act is not None:
            if isinstance(act, nn.ReLU) and act.inplace:
                a = 1.0
            else:
                a = act.get_equivalent_kernel_bias(w, b)[1]
                if a is None:
                    a = 1.0
            w.mul_(a)
            b = None
        return w, b

    def fuse(self):
        w_conv, b_conv = self.fuse_conv_bn_act(self.conv[0], self.conv[1], self.conv[2])
        self.conv = nn.Sequential(
            nn.Conv2d(self.conv[0].in_channels, self.conv[0].out_channels, self.conv[0].kernel_size,
                      self.conv[0].stride, self.conv[0].padding, self.conv[0].dilation, self.conv[0].groups, bias=True),
            nn.BatchNorm2d(self.conv[0].out_channels),
            self.conv[2]
        )
        self.conv[0].weight = nn.Parameter(w_conv)
        if b_conv is None:
            self.conv[0].bias = None
        else:
            self.conv[0].bias = nn.Parameter(b_conv)
        self.conv[1] = self.conv[1].float()
        self.conv[1].weight.data.zero_()
        self.conv[1].bias.data.zero_()
        self.conv[1].eps = 0.
        self.conv[1].momentum = None
        self.conv[1].training = False

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.inverted_residual = InvertedResidual(3, 32, 1, 0.5)
        self.features = nn.Sequential(
            self.inverted_residual,
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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

    def fuse_model(self):
        for m in self.modules():
            if isinstance(m, InvertedResidual):
                m.fuse()