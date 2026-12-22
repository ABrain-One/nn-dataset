import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1,bias=False)
        self.conv1 = nn.Sequential(self.conv1,nn.BatchNorm2d(32),nn.ReLU(True))
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2,padding=0,dilation=1)
        self.object_block_1 = Block(32,32)
        self.object_block_2 = Block(32,32)
        self.avg1 = nn.AdaptiveAvgPool2d((16,16))
        self.conv2 = nn.Conv2d(32,64,kernel_size=1,bias=False)
        self.conv2 = nn.Sequential(self.conv2,nn.BatchNorm2d(64),nn.ReLU(True))
        self.object_block_3 = Block(64,64)
        self.object_block_4 = Block(64,64)
        self.avg2 = nn.AdaptiveAvgPool2d((8,8))
        self.conv3 = nn.Conv2d(64,128,kernel_size=1,bias=False)
        self.conv3 = nn.Sequential(self.conv3,nn.BatchNorm2d(128),nn.ReLU(True))
        self.object_block_5 = Block(128,128)
        self.object_block_6 = Block(128,128)
        self.avg3 = nn.AdaptiveAvgPool2d((4,4))
        self.conv4 = nn.Conv2d(128,256,kernel_size=1,bias=False)
        self.conv4 = nn.Sequential(self.conv4,nn.BatchNorm2d(256),nn.ReLU(True))
        self.object_block_7 = Block(256,256)
        self.object_block_8 = Block(256,256)
        self.avg4 = nn.AdaptiveAvgPool2d((2,2))
        self.conv5 = nn.Conv2d(256,512,kernel_size=1,bias=False)
        self.conv5 = nn.Sequential(self.conv5,nn.BatchNorm2d(512),nn.ReLU(True))
        self.object_block_9 = Block(512,512)
        self.object_block_10 = Block(512,512)
        self.avg5 = nn.AdaptiveAvgPool2d((1,1))
        self.conv6 = nn.Conv2d(512,10,kernel_size=1,bias=False)
        # Set convolutional layer parameters
        self._cfg = {
            'num_classes': out_shape[0],
            'input_size': in_shape,
            'bn_momentum': 0.9,
            'bn_eps': 1e-5
        }
        self.init_weights()
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.classifier = nn.Linear(10, out_shape[0])

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.object_block_1(x)
        x = self.object_block_2(x)
        x = self.conv2(x)
        x = self.object_block_3(x)
        x = self.object_block_4(x)
        x = self.conv3(x)
        x = self.object_block_5(x)
        x = self.object_block_6(x)
        x = self.conv4(x)
        x = self.object_block_7(x)
        x = self.object_block_8(x)
        x = self.conv5(x)
        x = self.object_block_9(x)
        x = self.object_block_10(x)
        x = self.conv6(x)
        x = self.avg5(x)
        x = torch.flatten(x, 1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()


class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Block, self).__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Identity()

    def forward(self, x):
        return self.layers(x) + self.shortcut(x)