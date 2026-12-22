import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = in_channels * expand_ratio
        
        self.ops = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
    
    def forward(self, x):
        return x + self.ops(x) if self.use_res_connect else self.ops(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.norm = nn.BatchNorm2d(32)
        self.act = nn.ReLU()
        
        self.size = in_shape[2] // 2
        layers = [
            nn.Sequential(
                nn.Conv2d(32, 96, kernel_size=3, stride=2, padding=1), 
                nn.BatchNorm2d(96), 
                nn.ReLU(), 
                nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
            ),
            nn.Sequential(
                Block(96, 192, expand_ratio=4),
                Block(192, 192, expand_ratio=4)
            ),
            nn.Sequential(
                Block(192, 288, stride=2, expand_ratio=6),
                Block(288, 288, expand_ratio=6),
                Block(288, 288, expand_ratio=6)
            ),
            nn.Sequential(
                Block(288, 384, stride=2, expand_ratio=9),
                Block(384, 384, expand_ratio=9)
            ),
            nn.Conv2d(384, 768, kernel_size=1)
        ]
        self.layers = nn.ModuleList(layers)
        self.size //= 4
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.norm(x)
        x = self.act(x)
        for layer in self.layers:
            x = layer(x)
        x = nn.functional.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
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
            self.optimizer.step()