import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SimpleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, expansion, kernel_size=3, stride=1, padding=1):
        super(SimpleBlock, self).__init__()
        self.expansion = expansion
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.stride = stride
        self.sequential_conv = (stride != 1 or in_channels != out_channels * expansion)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.sequential_conv:
            identity = nn.functional.avg_pool2d(x, kernel_size=self.stride, stride=self.stride) \
                       * self.expansion

        out += identity
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.num_classes = int(out_shape[0])
        in_channels = in_shape[1]
        
        self.in_channels = 64
        self.first_kernel = 3
        self.first_stride = 1
        self.first_padding = 1
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, self.in_channels, self.first_kernel,
                      stride=self.first_stride, padding=self.first_padding, bias=False),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU(inplace=True)
        )
        
        self.feature_extractor = self._make_feature_extractor()
        self.classifier = nn.Linear(self.in_channels, self.num_classes)

    def _make_feature_extractor(self):
        layers = []
        expansion = 1
        block = SimpleBlock
        layers += [
            block(self.in_channels, 64, expansion, kernel_size=3, stride=1, padding=1)]
        self.in_channels = 64
        for i in range(1, 4):
            layers += [
                block(self.in_channels, 64, expansion, kernel_size=3, stride=1, padding=1)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.feature_extractor(x)
        x = nn.functional.avg_pool2d(x, x.size()[2:]).view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9))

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