import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32)
        self.layer2 = Block(32, 64, stride=2)
        self.layer3 = Block(64, 128, stride=2)
        self.layer4 = Block(128, 256, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)
        
        self._init_weights()
        
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = None
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def __repr__(self):
        return f"Net(params={500000})"


def check_shape(shape):
    return isinstance(shape, torch.Tensor) and shape.dim() == 4 and shape.shape[1] <= 3


def learn_and_infer(m, data, prm, device):
    m.train_setup(prm)
    _ = m.process_first(data[0])
    m.learn(data)
    m.eval()
    with torch.no_grad():
        preds = m(next(iter(data)).to(device))
    return preds


def select_transforms(mean, std):
    return nn.Sequential(
        nn.RandomResizedCrop(size=(32, 32), scale=(0.8, 1.2), ratio=(0.9, 1.1)),
        nn.RandomHorizontalFlip(),
        nn.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        nn.ToTensor(),
        nn.Normalize(mean, std)
    )

class UniqueModel:
    def __init__(self):
        self.model = None

    def learn(self, train_data, prm):
        device = torch.device('cpu')
        in_shape = (3, 32, 32)
        out_shape = torch.rand(1).max().int().tolist() + [100]
        
        self.model = Net(in_shape, out_shape, prm, device)
        mean = [0.4914, 0.4822, 0.4465]
        std = [0.2470, 0.2435, 0.2616]
        trans = select_transforms(mean, std)
        
        for _ in range(2):
            learn_and_infer(self.model, train_data, prm, device)
            if self.model.get_prev_size() < 500000:
                break
        
        self.final_module = trans

    def __call__(self, x):
        return self.final_module(x)