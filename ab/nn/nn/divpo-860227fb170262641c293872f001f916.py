import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = (stride == 1 and in_channels == out_channels)
        
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = nn.functional.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.bn2(out)
        out = nn.functional.relu(out, inplace=True)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.use_res_connect:
            out += identity

        return nn.functional.relu(out, inplace=True)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = int(out_shape[0])
        self.in_channels = in_shape[1]
        self.out_channels = [16, 24, 40, 80, 96, 192, 320]
        self.strides = [1, 1, 2, 2, 1, 2, 1]
        self.expand_ratios = [1, 6, 6, 6, 6, 6, 6]

        self.stem = nn.Conv2d(self.in_channels, self.out_channels[0], kernel_size=3, stride=self.strides[0], padding=1)
        self.bn = nn.BatchNorm2d(self.out_channels[0])
        self.layers = nn.ModuleList([
            Block(self.out_channels[i], self.out_channels[i+1], self.strides[i+1], self.expand_ratios[i+1]) 
            for i in range(len(self.out_channels) - 1)
        ])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.out_channels[-1], self.num_classes)
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn(x)
        x = nn.functional.relu(x, inplace=True)
        for layer in self.layers:
            x = layer(x)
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