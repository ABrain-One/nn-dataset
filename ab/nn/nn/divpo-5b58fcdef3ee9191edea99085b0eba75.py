import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, has_resid=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if stride != 1 or in_channels != out_channels:
            self.conv_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        else:
            self.conv_shortcut = nn.Identity()
        layers += [
            nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm2d(out_channels),
        ]
        self.layers = nn.Sequential(*layers)
        self.relu = nn.ReLU(inplace=True)
        self.has_resid = has_resid
    
    def forward(self, x):
        identity = x
        out = self.layers(x)
        if self.has_resid:
            out += self.conv_shortcut(identity)
        return self.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        stem_channels = 64
        
        self.conv_stem = nn.Conv2d(in_channels, stem_channels, kernel_size=7, stride=2, padding=3)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.body = nn.Sequential(
            Block(stem_channels, stem_channels, kernel_size=3, stride=1, padding=1, has_resid=False),
            Block(stem_channels, 128, kernel_size=3, stride=2, padding=1),
            Block(128, 128, kernel_size=3, stride=1, padding=1),
            Block(128, 256, kernel_size=3, stride=2, padding=1),
            Block(256, 256, kernel_size=3, stride=1, padding=1),
            Block(256, 256, kernel_size=3, stride=1, padding=1),
            Block(256, 512, kernel_size=3, stride=1, padding=1),
            Block(512, 512, kernel_size=3, stride=2, padding=1),
            Block(512, 512, kernel_size=3, stride=1, padding=1),
            Block(512, 512, kernel_size=3, stride=1, padding=1)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.pool(x)
        x = self.body(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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