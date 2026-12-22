import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = round(inp * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, kernel_size=1, stride=1, padding=0, groups=inp),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, kernel_size=1, stride=1, padding=0, groups=1),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, stride=1, expand_ratio=4),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(64, 64, stride=1, expand_ratio=4),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.fc = nn.Linear(6*6*64, out_shape[0])
        self.loss = nn.CrossEntropyLoss()
        self.train_criteria = (self.loss, )
        self._before_train(prm)

    def _before_train(self, prm):
        self.lr = prm['lr']
        self.momentum = prm['momentum']
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.lr, momentum=self.momentum)

    def learn(self, data):
        self.train()
        for inputs, labels in data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.loss(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def _is_onnx_export():
        return 'onnx' in sys.modules

    def _apply_expand_ratio_inverted_residual(self, m):
        if isinstance(m, InvertedResidual):
            if m.stride == 2:
                m.stride = 1
                m.use_res_connect = False
            if m.hidden_dim != 32:
                m.hidden_dim = 32
                m.conv[0] = nn.Conv2d(32, 32, kernel_size=1, stride=1, padding=0, groups=32)
                m.conv[1] = nn.BatchNorm2d(32)
                m.conv[3] = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32)
                m.conv[4] = nn.BatchNorm2d(32)
                m.conv[6] = nn.Conv2d(32, 32, kernel_size=1, stride=1, padding=0, groups=1)
                m.conv[7] = nn.BatchNorm2d(32)
                m.conv = nn.Sequential(*m.conv)
            m.expand_ratio = 4

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self._before_train(prm)
        self.to(self.device)
        self._apply_expand_ratio_inverted_residual(self)

    def __repr__(self):
        return '{name}(in_shape={in_shape}, out_shape={out_shape}, prm={prm}, device={device})'.format(
            name=self.__class__.__name__,
            in_shape=self.in_shape,
            out_shape=self.out_shape,
            prm=self.prm,
            device=self.device)

def train_setup(self, prm):
    return self

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)