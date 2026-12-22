import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # 3 for CIFAR-10
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(512, num_classes)
        )

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.dropout(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_structure(self):
        return [('conv1', 32, (3, 3), 1, False),
                ('bn1', 32),
                ('relu', True),
                ('maxpool', (2, 2)),
                ('avgpool', (6, 6)),
                ('dropout', 0.2),
                ('classifier', [
                    ('adaptiveavgpool', (6, 6)),
                    ('flatten'),
                    ('linear', 32 * 6 * 6, 512),
                    ('relu', True),
                    ('dropout', 0.5),
                    ('linear', 512, None)
                ])]

    def get_output_shape(self):
        batch_size = 1
        dummy_input = torch.randn(batch_size, *in_shape)
        with torch.no_grad():
            output = self.forward(dummy_input)
        return output.shape

def check_train_shape(train_shape):
    return len(train_shape) == 4 and train_shape[1] == 3

def get_train_data_transform():
    return nn.Sequential(
        nn.TrivialAugmentWide(num_magnitude_bins=31),
        nn.Normalize(0.5, 0.5)
    )

def get_best_hyperparameters(trial):
    learning_rate = trial.suggest_loguniform('lr', 1e-4, 1e-1)
    momentum = trial.suggest_uniform('momentum', 0.6, 0.99)
    return {'lr': learning_rate, 'momentum': momentum}

def train(net, prm, device, train_data):
    net.train_setup(prm)
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        net.optimizer.step()
    return net