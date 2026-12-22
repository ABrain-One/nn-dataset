import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SimpleBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(SimpleBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out


class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()

        self.device = device

        in_channels = in_shape[1]
        num_classes = out_shape[0]
        base_width = 16
        depth = [2, 2, 2]
        self.depth = sum(depth)

        # Construct network
        self.prim_conv = nn.Conv2d(in_channels, base_width, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(base_width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layers = self._make_layer(base_width, 64, depth[0])
        self.layers += self._make_layer(64, 128, depth[1], stride=2)
        self.layers += self._make_layer(128, 256, depth[2], stride=2)

        self.layers = nn.Sequential(*self.layers)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256 * SimpleBlock.expansion, num_classes)

        self.apply(_weights_init_kaiming)

        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        
    def _make_layer(self, in_channels: int, out_channels: int, blocks_num: int, stride=1) -> nn.Sequential:
        """ make resnet layers """ 
        strides = [stride] + [1]*(blocks_num - 1)

        layers = []
        for stride in strides:
            layers.append(SimpleBlock(in_channels, out_channels, stride))
            in_channels = out_channels * SimpleBlock.expansion
        
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prim_conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layers(x)

        x = self.avgpool(x)   
        x = x.reshape(x.size(0), -1)       
        x = self.fc(x)
        
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9), 
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)


    def learn(self, data_loader):
        self.train()
        running_loss = 0.0
        for i, data in enumerate(data_loader):
            inputs, labels = data
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.forward(inputs)
            loss = self.criteria[0](outputs, labels)
            
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / (i + 1)
        return epoch_loss
    

def _weights_init_kaiming(m):
    classname = m.__class__.__name__
    # print(classname)
    if classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in', nonlinearity='relu')
    elif classname.find('BatchNorm') != -1:
        m.weight.data.fill_(1.)
        m.bias.data.fill_(0.)