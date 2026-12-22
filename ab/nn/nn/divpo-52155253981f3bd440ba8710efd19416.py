import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (B, C, H, W)
        num_classes = int(out_shape[0])
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(32),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        )
        
        self.features = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.features2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        self.features3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.features4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((16, 16))
        
        self.content_features = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.content_features2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.content_features3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.content_features4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.content_features5 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.avgpool2 = nn.AdaptiveAvgPool2d((8, 8))
        
        self.content_features6 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.content_features7 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.content_features8 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.avgpool3 = nn.AdaptiveAvgPool2d((4, 4))
        
        self.content_features9 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.content_features10 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.avgpool4 = nn.AdaptiveAvgPool2d((2, 2))
        
        self.content_features11 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Mish(inplace=True),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Dropout(0.3)
        )
        
        self.avgpool5 = nn.AdaptiveAvgPool2d((1, 1))
        
        self.fc = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = self.features2(x)
        x = self.features3(x)
        x = self.features4(x)
        x = self.avgpool(x)
        
        x = self.content_features(x)
        x = self.content_features2(x)
        x = self.content_features3(x)
        x = self.content_features4(x)
        x = self.content_features5(x)
        x = self.avgpool2(x)
        
        x = self.content_features6(x)
        x = self.content_features7(x)
        x = self.content_features8(x)
        x = self.avgpool3(x)
        
        x = self.content_features9(x)
        x = self.content_features10(x)
        x = self.avgpool4(x)
        
        x = self.content_features11(x)
        x = self.avgpool5(x)
        
        x = torch.flatten(x, 1)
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