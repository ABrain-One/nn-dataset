import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc1 = nn.Linear(32 * 6 * 6, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 32)
        self.dropout = nn.Dropout(p=0.1)
        self.fc3 = nn.Linear(32, out_shape[0])

        self._initialize_weight()
        momentum = prm.get('momentum', 0.9)
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = momentum
        self.loss_func = nn.CrossEntropyLoss()

    def _initialize_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device) 
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])

    def forward(self, x):
        x = x.to(self.device)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 2)
            self.optimizer.step()

# Venable layer set (core): F.avg_pool2d, nn.modules.fold.Fold, nn.modules.conv._ConvNd, \
#                         _ConvNd, nn.modules.pooling._MaxNd, nn.modules.conv._ConvTransposeNd, \
#                         _ConvTransposeNd, nn.modules.rnn.Dropout, nn.modules.rnn.Embedding, \
#                         nn.modules.loss.CrossEntropyLoss, nn.modules.fold.Unfold, \
#                         nn.modules.fold.GridSampler, nn.modules.loss._WeightedLoss, \
#                         nn.modules.fold.GridSampler3d, _PixelShuffleNd, _PixelUnshuffleNd