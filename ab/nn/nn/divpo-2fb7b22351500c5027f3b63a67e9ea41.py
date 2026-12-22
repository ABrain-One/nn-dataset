import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class BottleneckBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, use_dropout=False, dropout_prob=0.0):
        super().__init__()
        mid_channels = out_channels // expansion
        self.use_projection = in_channels != out_channels or stride != 1
        self.projection = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0) if self.use_projection else nn.Identity()
        self.dropout = nn.Dropout(dropout_prob) if use_dropout else nn.Identity()
        
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out = self.dropout(out)
        
        out += self.projection(identity)
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # 3 for CIFAR-10
        num_classes = int(out_shape[0])  # 10 for CIFAR-10
        stem_filter_size = 7
        stem_stride = 2
        stem_padding = (stem_filter_size - 1) // 2
        
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=stem_filter_size, stride=stem_stride, padding=stem_padding)
        self.bn_stem = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = nn.Sequential(
            BottleneckBlock(64, 64, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0)),
            nn.Sequential(
                BottleneckBlock(64, 64, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0)),
                BottleneckBlock(64, 64, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0))
            )
        )
        
        self.layer2 = nn.Sequential(
            BottleneckBlock(64, 128, stride=2, expansion=2, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0)),
            nn.Sequential(
                BottleneckBlock(128, 128, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0)),
                BottleneckBlock(128, 128, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0))
            ),
            nn.Sequential(
                BottleneckBlock(128, 128, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0))
            )
        )
        
        self.layer3 = nn.Sequential(
            BottleneckBlock(128, 256, stride=2, expansion=4, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0)),
            nn.Sequential(
                BottleneckBlock(256, 256, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0)),
                BottleneckBlock(256, 256, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0)),
                nn.Sequential(
                    BottleneckBlock(256, 256, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0))
                )
            ),
            nn.Sequential(
                BottleneckBlock(256, 256, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0))
            )
        )
        
        self.layer4 = nn.Sequential(
            BottleneckBlock(256, 512, stride=1, expansion=8, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0)),
            nn.Sequential(
                BottleneckBlock(512, 512, stride=1, expansion=1, use_dropout='dropout' in prm, dropout_prob=prm.get('dropout', 0.0))
            )
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn_stem(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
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