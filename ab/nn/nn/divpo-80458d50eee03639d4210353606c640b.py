import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        out_channels = out_shape[0]
        self.in_channels = 32
        self.num_classes = out_channels
        self.dropout_rate = prm.get('dropout', 0.3)
        self.conv1 = nn.Conv2d(in_channels, self.in_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(self.in_channels, self.in_channels, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(self.in_channels, 256)
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.fc2 = nn.Linear(256, self.num_classes)

        self._init_weight()



    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)



    def forward(self, x):
        x = self.conv1(x)
        x = nn.functional.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = nn.functional.relu(x)
        x = self.pool(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc1(x)
        x = nn.functional.relu(x)
        x = self.dropout(x)
        out = self.fc2(x)
        return out

    def supported_hyperparameters(self):
        return {'lr', 'momentum', 'dropout'}

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 2.0)
            self.optimizer.step()

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        lr = prm.get('lr', 0.01)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=lr,
            momentum=prm.get('momentum', 0.9),
        )
        self.learn = self.learn