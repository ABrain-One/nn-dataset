import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ResBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.layers(x))

    def get_params(self):
        return [self.layers[0].weight, self.layers[2].weight]

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        assert in_channels in {3, 6}, in_channels
        out_channels = 32
        out_channels_t = 32 * 4
        out_channels_s = 32 * 2
        out_channels_x = 32 * 2
        out_channels_y = 32 * 2
        kernel_size_x = 3
        kernel_size_y = 3
        stride_x = stride_y = 2
        padding_x = padding_y = 1
        num_classes = out_shape[0]

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.res_block_t = ResBlock(out_channels)

        self.trans1 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels_t, kernel_size=3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels_t),
            nn.ReLU(inplace=True)
        )

        self.trans2 = nn.Sequential(
            nn.Conv2d(out_channels_t, out_channels_s, kernel_size=3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels_s),
            nn.ReLU(inplace=True)
        )

        self.res_block_x = ResBlock(out_channels_s)

        self.trans3 = nn.Sequential(
            nn.Conv2d(out_channels_s, out_channels_x, kernel_size=3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels_x),
            nn.ReLU(inplace=True)
        )

        self.res_block_y = ResBlock(out_channels_x)

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.conv2 = nn.Conv2d(out_channels_y, out_channels_y, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels_y)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(out_channels_y, num_classes)

        self.__setattr__('weight_decay', prm.get('weight_decay', 0.0))

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.res_block_t(x)

        x = self.trans1(x)
        x = self.trans2(x)

        x = self.res_block_x(x)
        x = self.maxpool(x)

        y = self.trans3(x)
        y = self.res_block_y(y)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=self.weight_decay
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()