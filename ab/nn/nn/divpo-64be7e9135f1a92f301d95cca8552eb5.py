import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv1 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.batchnorm1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
                                                                     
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
                                                                     
    def learn(self, train_data):
        self.train()
        for batch_size in [32, 64, 32, 64, 32, 32, 64, 64, 32, 64]:
            for inputs, labels in train_data:
                inputs = inputs.to(self.device)
                inputs = inputs.resize_(inputs.shape[0], *[e for e in self.stem(inputs).shape[1:]])
                inputs = inputs.resize_(batch_size, *[e for e in inputs.shape[1:]])
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 3)
                self.optimizer.step()
                break
        self.criterion = nn.CrossEntropyLoss().to(self.device)
                                                                     
    def learn(self, train_data):
        self.train()
        import torch.optim
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=0.01, 
            momentum=0.9, 
            weight_decay=0.0001
        )
        for batch_size in [32, 64, 32, 64, 32, 32, 64, 64, 32, 64]:
            for inputs, labels in train_data:
                inputs = inputs.to(self.device)
                inputs = inputs.resize_(inputs.shape[0], *[e for e in self.stem(inputs).shape[1:]])
                inputs = inputs.resize_(batch_size, *[e for e in inputs.shape[1:]])
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 3)
                self.optimizer.step()
                break
        self.criterion = nn.CrossEntropyLoss().to(self.device)
                                                                     
    def forward(self, x):
        x = self.stem(x)
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
                                                                     
    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9), 
            weight_decay=prm.get('weight_decay', 0.0001)
        )
                                                                     
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
                                                                     
    def to_biz_model(self):
        biz_model = BizClass(self, 10)       
        return biz_model
                                                                     
    class BizClass(nn.Module):
        def __init__(self, main_module, pooling_size):
            super().__init__()
            self.main_module = main_module
            self.avgpool = nn.AdaptiveAvgPool2d((pooling_size, pooling_size))
            self.classifier = nn.Linear(main_module.classifier[-1].in_features, 10)
        
        def forward(self, x):
            x = self.main_module(x)
            x = self.avgpool(x)
            x = x.flatten(1)
            x = self.classifier(x)
            return x
        def train_setup(self, prm):
            self.to(self.cpu)
            self.criteria = (nn.CrossEntropyLoss().cpu(),)
            self.optimizer = torch.optim.SGD(
                self.parameters(), 
                lr=prm.get('learning_rate', 0.01), 
                momentum=prm.get('momentum', 0.9))
        
        def learn(self, train_data):
            self.train()
            for inputs, labels in train_data:
                inputs = inputs.cpu()
                labels = labels.cpu()
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                loss.backward()
                nn.utils.clip