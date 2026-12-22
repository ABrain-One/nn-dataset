import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.stem = nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stage1 = nn.Sequential(
            Block(64, 64, stride=1, expansion=1, bn_eps=1e-5, bn_mom=0.9, prm=prm),
            Block(64, 64, stride=1, expansion=1, bn_eps=1e-5, bn_mom=0.9, prm=prm)
        )
        self.stage2 = nn.Sequential(
            Block(64, 128, stride=2, expansion=4, bn_eps=1e-5, bn_mom=0.9, prm=prm),
            Block(128, 128, stride=1, expansion=1, bn_eps=1e-5, bn_mom=0.9, prm=prm),
            Block(128, 128, stride=1, expansion=1, bn_eps=1e-5, bn_mom=0.9, prm=prm)
        )
        self.stage3 = nn.Sequential(
            Block(128, 256, stride=2, expansion=4, bn_eps=1e-5, bn_mom=0.9, prm=prm),
            Block(256, 256, stride=1, expansion=1, bn_eps=1e-5, bn_mom=0.9, prm=prm),
            Block(256, 256, stride=1, expansion=1, bn_eps=1e-5, bn_mom=0.9, prm=prm),
            Block(256, 256, stride=1, expansion=1, bn_eps=1e-5, bn_mom=0.9, prm=prm)
        )
        self.stage4 = nn.Sequential(
            Block(256, 512, stride=2, expansion=4, bn_eps=1e-5, bn_mom=0.9, prm=prm),
            Block(512, 512, stride=1, expansion=1, bn_eps=1e-5, bn_mom=0.9, prm=prm)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = nn.functional.relu(x, inplace=True)
        x = self.maxpool(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, bn_eps, bn_mom, prm):
        super().__init__()
        self.use_residual = stride == 1 and in_channels == out_channels
        hidden_dim = int(round(in_channels * expansion))
        self.expand_conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)
        self.expand_bn = nn.BatchNorm2d(hidden_dim, eps=bn_eps, momentum=bn_mom)
        self.dw_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False)
        self.dw_bn = nn.BatchNorm2d(hidden_dim, eps=bn_eps, momentum=bn_mom)
        self.se_reduce = nn.Conv2d(hidden_dim, hidden_dim // 16, kernel_size=1)
        self.se_expand = nn.Conv2d(hidden_dim // 16, hidden_dim, kernel_size=1)
        self.contract_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.contract_bn = nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_mom)
        if self.use_residual:
            self.add = nn.Identity()
        else:
            self.add = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        identity = self.add(x)
        x = self.expand_conv(x)
        x = self.expand_bn(x)
        x = nn.functional.relu(x, inplace=True)
        x = self.dw_conv(x)
        x = self.dw_bn(x)
        x = nn.functional.relu(x, inplace=True)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = self.se_reduce(x)
        x = nn.functional.relu(x, inplace=True)
        x = self.se_expand(x)
        x = nn.functional.hardsigmoid(x, inplace=True)
        x = x.view(x.size(0), x.size(1), 1, 1)
        x = x * nn.functional.relu(x, inplace=True)
        x = self.contract_conv(x)
        x = self.contract_bn(x)
        x = x + identity
        return x