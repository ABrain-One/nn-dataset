import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv1 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.batch_norm1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.batch_norm2 = nn.BatchNorm2d(64)
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc1 = nn.Linear(64 * 6 * 6, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.momentum = prm.get('momentum', 0.9)
        self.learning_rate = prm.get('lr', 0.01)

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

    def learn(self, train_data):
        self.train()
        for params in self.parameters():
            params.requires_grad = True
        optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate, momentum=self.momentum)
        for input, target in train_data:
            input, target = input.to(self.device), target.to(self.device)
            optimizer.zero_grad()
            output = self.forward(input)
            loss = nn.CrossEntropyLoss()(output, target)
            loss.backward()
            optimizer.step()

    def forward(self, x):
        x = self.stem(x)
        x = self.relu(self.batch_norm1(self.conv1(x)))
        x = self.dropout(self.max_pool(self.conv2(x)))
        x = self.relu(self.batch_norm2(self.conv3(x)))
        x = self.max_pool(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
        self.momentum = prm.get('momentum', 0.9)
        self.learning_rate = prm.get('lr', 0.01)

    def learn(self, train_data):
        self.train()
        for params in self.parameters():
            params.requires_grad = True
        for _, params_group in enumerate(self.optimizer.param_groups):
            params_group['momentum'] = self.momentum
            params_group['lr'] = self.learning_rate
        for input, target in train_data:
            input, target = input.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self.forward(input)
            loss = self.criteria[0](output, target)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()