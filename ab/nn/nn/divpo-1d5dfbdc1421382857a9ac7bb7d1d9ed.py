import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.3))
        self.features = nn.Sequential(
            self.conv1,
            self.relu,
            self.pool,
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            self.relu,
            self.pool,
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            self.relu,
            self.pool,
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            self.relu,
            self.pool,
            nn.AdaptiveAvgPool2d((6, 6))  # fixed size for edge-friendly model
        )
        self.classifier = nn.Sequential(
            nn.Linear(256 * 6 * 6, 4096),
            self.relu,
            self.dropout,
            nn.Linear(4096, 4096),
            self.relu,
            self.dropout,
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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
            weight_decay=0.0001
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

# This code will be executed by the evaluator to train and validate the model.
# It should only define the Net class and its associated methods.
# All other utility functions and helper classes should be defined outside the class.