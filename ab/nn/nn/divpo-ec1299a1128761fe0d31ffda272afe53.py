import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.ln1 = nn.LayerNorm([16, in_shape[2], in_shape[3]])
        self.act1 = nn.GELU()
        self.zeroblock1 = ZeroBlock(16, 32, stride=2, hidden_dim=64)
        self.zeroblock2 = ZeroBlock(32, 64, stride=2, hidden_dim=128)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, out_shape[0])
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.ln1(x)
        x = self.act1(x)
        x = self.zeroblock1(x)
        x = self.zeroblock2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

class ZeroBlock(nn.Module):
    def __init__(self, dim_in, dim_out, stride, hidden_dim):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.stride = stride
        self.hidden_dim = hidden_dim
        self.network = nn.Sequential(
            nn.Conv2d(dim_in, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim_out, kernel_size=1, bias=(dim_in != dim_out)),
            nn.BatchNorm2d(dim_out),
            nn.Dropout(p=0.1)
        )
        self.shortcut = nn.Identity()
        if dim_in != dim_out:
            self.shortcut = nn.Conv2d(dim_in, dim_out, kernel_size=1, stride=stride)
    
    def forward(self, x):
        return self.shortcut(x) + self.network(x)