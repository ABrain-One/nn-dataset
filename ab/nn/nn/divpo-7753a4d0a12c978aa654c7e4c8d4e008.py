import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2)
        )
        self.features = nn.Sequential(
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        self.features2 = nn.Sequential(
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((16, 16))
        self.features3 = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(1)
        )
        self.features4 = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        self.features5 = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        self.avgpool2 = nn.AdaptiveAvgPool2d((8, 8))
        self.features6 = nn.Sequential(
            nn.BatchNorm2d(192),
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(1)
        )
        self.features7 = nn.Sequential(
            nn.BatchNorm2d(192),
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        self.features8 = nn.Sequential(
            nn.BatchNorm2d(192),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        self.avgpool3 = nn.AdaptiveAvgPool2d((4, 4))
        self.features9 = nn.Sequential(
            nn.BatchNorm2d(384),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(1)
        )
        self.features10 = nn.Sequential(
            nn.BatchNorm2d(384),
            nn.Conv2d(384, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        self.features11 = nn.Sequential(
            nn.BatchNorm2d(384),
            nn.Conv2d(384, 768, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        self.avgpool4 = nn.AdaptiveAvgPool2d((2, 2))
        self.features12 = nn.Sequential(
            nn.BatchNorm2d(768),
            nn.Conv2d(768, 768, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(1)
        )
        self.features13 = nn.Sequential(
            nn.BatchNorm2d(768),
            nn.Conv2d(768, 768, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2)
        )
        self.ap = nn.AdaptiveAvgPool2d(1)
        self.dd = nn.Dropout(0.3)
        self.fc = nn.Linear(768, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = self.features2(x)
        x = self.avgpool(x)
        x = self.features3(x)
        x = self.features4(x)
        x = self.features5(x)
        x = self.avgpool2(x)
        x = self.features6(x)
        x = self.features7(x)
        x = self.features8(x)
        x = self.avgpool3(x)
        x = self.features9(x)
        x = self.features10(x)
        x = self.features11(x)
        x = self.avgpool4(x)
        x = self.features12(x)
        x = self.features13(x)
        x = self.ap(x)
        x = x.view(x.size(0), -1)
        x = self.dd(x)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0)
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