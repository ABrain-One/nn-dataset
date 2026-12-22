import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1,bias=False)
        self.conv1 = nn.Sequential(self.conv1,nn.BatchNorm2d(32),nn.ReLU(),nn.Dropout(0.2))
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1,bias=False)
        self.conv2 = nn.Sequential(self.conv2,nn.BatchNorm2d(64),nn.ReLU(),nn.Dropout(0.2))
        self.build_features(64,32) 
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(32, out_shape[0])
        self._initialize_weights()

        learning_rate = prm.get('lr', 0.01)
        momentum = prm.get('momentum', 0.9)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.parameters(), lr = learning_rate, momentum=momentum,nesterov=True)

    def build_features(self, input, output):
        self.features = nn.Sequential()
        self.features.add_module("avg", nn.AvgPool2d(2))
        self.features.add_module("negex", nn.Conv2d(input, input , kernel_size=1, bias=False))
        self.features.add_module("relu",nn.ReLU(inplace=True))
        self.features.add_module("conv_reduce", nn.Conv2d(input, output,kernel_size=1, bias=False))
        self.features.add_module("bn1", nn.BatchNorm2d(output))


    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m,nn.Linear):
                nn.init.normal_(m.weight,0,0.01)
                m.bias.data.zero_()


    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.features(x)
        x = self.avgpool(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(),3)
            self.optimizer.step()