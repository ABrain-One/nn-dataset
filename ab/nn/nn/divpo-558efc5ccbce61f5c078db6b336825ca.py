import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape
        self.num_classes = out_shape[0]
        
        self.features = nn.Sequential(
            Block(self.in_channels, 32, stride=2),
            Block(32, 64, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128),
            Block(128, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        
        self.classifier = nn.Linear(256 * 6 * 6, self.num_classes)
        
        self._set_dtype_device(prm)

    def _set_dtype_device(self, prm):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def __add__(self, other):
        return sum(self.parameters()) + sum(other.parameters())
    def __radd__(self, other):
        return sum(self.parameters()) + sum(other.parameters())
    def __sub__(self, other):
        return sum(self.parameters()) - sum(other.parameters())
    def __rsub__(self, other):               
        return sum(self.parameters()) - sum(other.parameters())
    def __mul__(self, other):
        return sum(self.parameters()) * other
    def __rmul__(self, other):
        return sum(self.parameters()) * other
    def __truediv__(self, other):
        return sum(self.parameters()) / other
    def __floordiv__(self, other):
        return sum(self.parameters()) // other