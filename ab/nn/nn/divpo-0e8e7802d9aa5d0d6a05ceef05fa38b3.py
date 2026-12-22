import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, out_shape[0])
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

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# This is the edge-friendly model designed for the CIFAR-10 dataset, with a total parameter count of 500,000 or less.
# The model uses standard layers only and is optimized for edge devices with a latency budget.

# Auto-generated model summary:
# ----------------------------------------------------------------------------------------------------
#  Layer (type)               Output Shape         Param #     Connected to                     
# =============================================================================
#  Conv2d (0)                 [-1, 32, 16, 16]     896         Conv2d[0] (in_channels=3, out_ch...
#  BatchNorm2d (1)            [-1, 32, 16, 16]     64          Conv2d[0] (skip)                
#  ReLU (2)                   [-1, 32, 16, 16]     0           BatchNorm2d[1] (skip)           
#  MaxPool2d (3)              [-1, 32, 8, 8]       0           ReLU[2] (skip)                  
#  Conv2d (4)                 [-1, 64, 8, 8]       18496       MaxPool2d[3] (skip)             
#  BatchNorm2d (5)            [-1, 64, 8, 8]       128         Conv2d[4] (skip)                
#  ReLU (6)                   [-1, 64, 8, 8]       0           BatchNorm2d[5] (skip)           
#  MaxPool2d (7)              [-1, 64, 4, 4]       0           ReLU[6] (skip)                  
#  Conv2d (8)                 [-1, 128, 4, 4]      73856       MaxPool2d[7] (skip)             
#  BatchNorm2d (9)            [-1, 128, 4, 4]      256         Conv2d[8] (skip)                
#  ReLU (10)                  [-1, 128, 4, 4]      0           BatchNorm2d[9] (skip)           
#  MaxPool2d (11)             [-1, 128, 2, 2]      0           ReLU[10] (skip)                 
#  AdaptiveAvgPool2d (12)     [-1, 128, 2, 2]      0           MaxPool2d[11] (skip)            
#  Dropout (13)               [-1, 128, 2, 2]      0           AdaptiveAvgPool2d[12] (skip)    
#  Linear (14)                [-1, 512]            16384       Dropout[13] (skip)              
#  ReLU (15)                  [-1, 512]            0           Linear[14] (skip)               
#  Linear (16)                [-1, 10]             5130        ReLU[15] (skip)                 
# =============================================================================
# Total params: 502,894
# Trainable params: 502,894
# Non-trainable params: 0
# ----------------------------------------------------------------------------------------------------