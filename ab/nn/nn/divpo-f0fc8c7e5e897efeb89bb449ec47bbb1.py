import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ConvBnReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1):
        super(ConvBnReLU, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            ConvBnReLU(in_channels, 32, 3, 1, 1),
            ConvBnReLU(32, 32, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            ConvBnReLU(32, 64, 3, 1, 1),
            ConvBnReLU(64, 64, 3, 1, 1),
            nn.MaxPool2d(2, 2),
            ConvBnReLU(64, 128, 3, 1, 1),
            ConvBnReLU(128, 128, 3, 1, 1),
            nn.MaxPool2d(2, 2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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


def check_shape_equal(x, y):
    return x.shape == y.shape


class TestNet(nn.Module):
    def __init__(self, in_shape, out_shape):
        super(TestNet, self).__init__()
        self.net = Net(in_shape, out_shape, None, None)
        self.in_shape = (1, 3, 32, 32)
        self.out_shape = (10,)

    def forward(self, x):
        return self.net(x)

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(self.parameters(), lr=0.01)
        self.criterion = nn.CrossEntropyLoss()

    def learn(self, data_roll):
        self.train()
        for batch_idx, (inputs, targets) in enumerate(data_roll):
            inputs, targets = inputs.to(self.cpu_device), targets.to(self.cpu_device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

    def __initialize_weight(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def __apply_weight_init(self):
        self.apply(self.__initialize_weight)

    def __apply_activation_clip(self):
        for m in self.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = True
                m.register_forward_hook(self.__clip_relu_activation)

    def __clip_relu_activation(self, m, input, output):
        output.clamp_(min=0)

    def __apply_dropout(self):
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.5

    def __apply_pooling(self):
        for m in self.modules():
            if isinstance(m, nn.MaxPool2d):
                m.kernel_size = (2, 2)
                m.stride = (2, 2)
                m.padding = (0, 0)
                m.ceil_mode = False
                m.return_indices = False

    def __apply_padding(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.padding = (1, 1)

    def __apply_stride(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.stride = (2, 2)

    def __apply_padding_and_stride(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.stride = (2, 2)
                m.padding = (1, 1)

    def __apply_dilation(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.dilation = (2, 2)

    def __apply_groups(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.groups = 2

    def __apply_norm(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.1

    def __apply_interpolation(self):
        for m in self.modules():
            if isinstance(m, nn.Upsample):
                m.scale_factor = 2

    def __apply_softmax(self):
        for m in self.modules():
            if isinstance(m, nn.Softmax):
                m.dim = 1

    def __apply_upsample(self):
        for m in self.modules():
            if isinstance(m, nn.Upsample):
                m.scale_factor = 2
                m.mode = 'bilinear'
                m.align_corners = False

    def __apply_pooling_and_interpolation(self):
        for m in self.modules():
            if isinstance(m, nn.MaxPool2d):
                m.kernel_size = (2, 2)
                m.stride = (2, 2)
                m.padding = (0, 0)
                m.ceil_mode = False
                m.return_indices = False
            if isinstance(m, nn.Upsample):
                m.scale_factor = 2
                m.mode = 'bilinear'
                m.align_corners = False

    def __apply_padding_and_interpolation(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.padding = (1, 1)
            if isinstance(m, nn.Upsample):
                m.scale_factor = 2
                m