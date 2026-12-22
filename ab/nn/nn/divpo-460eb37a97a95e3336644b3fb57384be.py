import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block
class SimpleBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1):
        super(SimpleBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != out_planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_planes)
            )
            
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        
        out += self.shortcut(x)
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple[int], out_shape: tuple[int], prm: dict[str, float], device: str | torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        base_width = 16
        self.dropout_rate = prm.get('dropout', 0.0)
        
        self.conv1 = nn.Conv2d(in_channels, base_width, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(base_width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(base_width, base_width * 2, 2, stride=1)
        self.layer2 = self._make_layer(base_width * 2, base_width * 4, 2, stride=2)
        self.layer3 = self._make_layer(base_width * 4, base_width * 8, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.drop = nn.Dropout(self.dropout_rate)
        self.fc = nn.Linear(base_width * 8, num_classes)

        self.criteria = nn.CrossEntropyLoss().to(device)

    def _make_layer(self, in_planes: int, out_planes: int, num_blocks: int, stride: int=1) -> nn.Sequential:
        strides = [stride] + [1]*(num_blocks-1)
        blocks = []
        for stride in strides:
            blocks.append(SimpleBlock(in_planes, out_planes, stride))
            in_planes = out_planes
        return nn.Sequential(*blocks)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.drop(x)
        x = self.fc(x)

        return x
    
    def train_setup(self, prm: dict[str, float]):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])

    def learn(self, data_loader: torch.utils.data.DataLoader):
        self.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in data_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self(images)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = running_loss / len(data_loader)
        acc = 100 * correct / total
        return avg_loss, acc

# Please note that this model is designed with a tight latency budget in mind,
# so some trade-offs might have been made regarding complexity and performance.
# The model is based on a simplified version of a ResNet-like architecture.