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
        self.dropout_rate = prm.get('dropout', 0.0)
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(2), 
            self._make_layer(ConvBlock, 32, 64, 1), 
            nn.MaxPool2d(2), 
            self._make_layer(ConvBlock, 64, 128, 1), 
            nn.MaxPool2d(2), 
            ConvBlock(128, 256, dropout=self.dropout_rate)
        )
        self.classifier = nn.Linear(256, self.num_classes)
    
    def _make_layer(self, block, in_channels, out_channels, num_blocks):
        layers = []
        layers.append(block(in_channels, out_channels, dropout=self.dropout_rate))
        for _ in range(1, num_blocks):
            layers.append(block(out_channels, out_channels, dropout=self.dropout_rate))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem_bn(self.stem(x))
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((1, 1))(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=prm.get('weight_decay', 0.0) if 'weight_decay' in prm else 0.0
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()
            
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super(ConvBlock, self).__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)