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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.conv1_bn = nn.BatchNorm2d(32)
        self.conv1_relu = nn.ReLU(inplace=True)
        self.conv1_maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.conv2_bn = nn.BatchNorm2d(64)
        self.conv2_relu = nn.ReLU(inplace=True)
        self.conv3_maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        
        self.avg_pool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Linear(64 * 7 * 7, self.num_classes)

        for p in self.modules():
            if isinstance(p, nn.Conv2d):
                nn.init.kaiming_normal_(p.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(p, (nn.BatchNorm2d, nn.Linear)):
                nn.init.constant_(p.bias, 0)

    def forward(self, x):
        x = self.conv1_maxpool(self.conv1_relu(self.conv1_bn(self.conv1(x))))
        x = self.conv3_maxpool(self.conv2_relu(self.conv2_bn(self.conv2(x))))
        x = self.avg_pool(x)
        x = self.classifier(x.view(x.size(0), -1))
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0)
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