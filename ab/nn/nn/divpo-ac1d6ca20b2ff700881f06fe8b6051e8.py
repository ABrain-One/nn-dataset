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
        self.layers = nn.Sequential(
            Block(64, 64, stride=1, num_groups=32, expansion=1, prm=prm),
            Block(64, 128, stride=2, num_groups=16, expansion=2, prm=prm),
            Block(128, 256, stride=2, num_groups=8, expansion=4, prm=prm),
            Block(256, 512, stride=2, num_groups=4, expansion=8, prm=prm)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, self.num_classes)
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x)
        x = self.layers(x)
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

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, num_groups, expansion, prm):
        super().__init__()
        hidden_dim = in_channels * expansion
        self.use_shortcut = stride == 1 and in_channels == out_channels
        self.expand_conv = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False) if expansion != 1 else nn.Identity()
        self.expand_bn = nn.BatchNorm2d(hidden_dim)
        self.depthwise_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=num_groups, bias=False)
        self.depthwise_bn = nn.BatchNorm2d(hidden_dim)
        self.se_reduc = nn.Conv2d(hidden_dim, hidden_dim // 16, kernel_size=1)
        self.se_expand = nn.Conv2d(hidden_dim // 16, hidden_dim, kernel_size=1)
        self.squeeze_excite = nn.Sigmoid()
        self.project_conv = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.project_bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        x = self.expand_conv(x)
        x = self.expand_bn(x)
        x = self.activation(x)
        x = self.depthwise_conv(x)
        x = self.depthwise_bn(x)
        x = self.activation(x)
        se = x
        se = nn.functional.adaptive_avg_pool2d(se, output_size=(1, 1))
        se = self.se_reduc(se)
        se = self.se_expand(se)
        x = x * self.squeeze_excite(se)
        x = self.project_conv(x)
        x = self.project_bn(x)
        if self.use_shortcut:
            x += identity
        return self.activation(x)