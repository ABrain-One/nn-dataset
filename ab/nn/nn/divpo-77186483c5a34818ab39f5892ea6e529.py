import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1,bias=False)
        self.conv1 = nn.Sequential(self.conv1,nn.BatchNorm2d(32),nn.ReLU(inplace=True))
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2,padding=0,dilation=1)
        self.object1=self._make_layer(32, 32, 3,1)
        self.object2=self._make_layer(32, 64, 3,1)
        self.avg1=nn.AdaptiveAvgPool2d((6,6))
        self.max2 = nn.MaxPool2d(kernel_size=2)
        self.object3=self._make_layer(64, 64, 3,1)
        self.object4=self._make_layer(64, 128, 3,1)
        self.avg2 = nn.AdaptiveAvgPool2d((6, 6))
        self.max3 = nn.MaxPool2d(kernel_size=2)
        self.object5=self._make_layer(128, 128, 3,1)
        self.object6=self._make_layer(128, 256, 3,1)
        self.avg3 = nn.AdaptiveAvgPool2d((6, 6))
        self.max4 = nn.MaxPool2d(kernel_size=2)
        self.object7=self._make_layer(256, 256, 3,1)
        self.object8=self._make_layer(256, 512, 3,1)
        self.avg4 = nn.AdaptiveAvgPool2d((6, 6))
        self.relu = nn.ReLU()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self._initialize_weights()
        self.classifier = nn.Linear(512, out_shape[0]).to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )


    def _make_layer(self, in_channel, out_channel, block_num, stride=1):
        lay_list = []
        lay_list.append(nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=stride, padding=1, bias=False))
        lay_list.append(nn.BatchNorm2d(out_channel))
        lay_list.append(nn.ReLU())
        for i in range(1,block_num):
            lay_list.append(nn.Conv2d(out_channel,out_channel,kernel_size=3,stride=1,padding=1,bias=False))
            lay_list.append(nn.BatchNorm2d(out_channel))
            lay_list.append(nn.ReLU())
        return nn.Sequential(*lay_list)


    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.object1(x)
        x = self.avg1(x)
        x = self.max2(x)
        x = self.object2(x)
        x = self.avg2(x)
        x = self.max3(x)
        x = self.object3(x)
        x = self.avg3(x)
        x = self.max4(x)
        x = self.object4(x)
        x = self.avg4(x)
        x = self.object5(x)
        x = self.object6(x)
        x = self.object7(x)
        x = self.object8(x)

        x = self.avgpool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)