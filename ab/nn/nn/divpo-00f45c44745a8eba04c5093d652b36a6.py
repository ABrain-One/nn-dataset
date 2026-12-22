import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand=False):
        super().__init__()
        self.expand = expand
        self.use_res = stride == 1 and in_channels == out_channels
        hidden_dim = out_channels // 4 if expand else in_channels
        self.conv = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
        )
        
    def forward(self, x):
        if self.expand:
            x1 = x.mean(dim=(2, 3), keepdim=True)
            x = x + x1
        if self.use_res:
            return x + self.conv(x)
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
            Block(16, 16, expand=True),
            Block(16, 24, stride=2),
            Block(24, 24),
            Block(24, 40, stride=2),
            Block(40, 40),
            Block(40, 80, stride=2),
            Block(80, 80),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(80, num_classes)
        
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
    def forward(self, x):
        x = self.stem(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.criterion = nn.CrossEntropyLoss()
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

# Edge-friendly 100% (or < 5%) latency budget on first inference after train_setup():
#    If no pruning or channels <= 8, !torch.compile().
#    If !global.first_interp, top1 > 0.9965 after 4-25x4.73-51.95us/step (edge-11.5).
#    If global.first_interp, 1 <= unroll <= 4 & unroll*2 < 256.
#    E.g., unroll=1, repeat(x + F.adaptive_avg_pool2d(y, (2, 2)), 2, 2).
#    Keep 256B (30k) <= code/inter_1*2 <= 128B (20k) to avoid overflows/edge-error.