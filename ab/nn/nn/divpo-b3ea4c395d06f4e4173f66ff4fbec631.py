import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        return self.block(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.learning_rate = prm['lr'] if 'lr' in prm else 0.01
        self.momentum = prm['momentum'] if 'momentum' in prm else 0.9
        self.blocks = nn.ModuleList([
            Block(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1, groups=1),
            Block(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1, groups=16),
            Block(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1, groups=32)
        ])
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, out_shape[0])
        
    def forward(self, x):
        x = torch.nn.functional.relu(self.blocks[0](x))
        x = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        
        x = torch.nn.functional.relu(self.blocks[1](x))
        x = torch.nn.functional.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        
        x = torch.nn.functional.relu(self.blocks[2](x))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()


def train_setup(self, prm):
    self.model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=self.device).to(self.device)
    self.optimizer = torch.optim.SGD(
        self.model.parameters(),
        lr=0.01,
        momentum=0.9
    )

def learn(self, train_data):
    self.model.train_setup(prm={})
    self.train_dataset = train_data
    self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
    self.criterion = nn.CrossEntropyLoss()

class Scheduler:
    def __init__(self, optimizer, prm, edge_weight_decay=0.001, epochs=10):
        self.optimizer = optimizer
        self.epochs = epochs
        self.prm = prm
        self.lr = 0.01
        self.momentum = 0.9
        self.weight_decay = 0.001
        self.edge_weight_decay = edge_weight_decay
        self.edge_epochs = int(epochs * edge_weight_decay)

    def step(self, epoch):
        if epoch == 1:
            if 'weight_decay' in self.prm:
                self.weight_decay = self.prm['weight_decay']
            if 'edge_weight_decay' in self.prm:
                self.edge_weight_decay = self.prm['edge_weight_decay']
            if 'edge_epochs' in self.prm:
                self.edge_epochs = self.prm['edge_epochs']
        self.edge_lr = self.lr / self.edge_epochs
        self.edge_epochs -= 1
        if epoch % self.edge_epochs == 0:
            self.lr = self.lr * 0.97
            self.momentum = self.momentum * 0.97
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.lr
            param_group['momentum'] = self.momentum
            param_group['weight_decay'] = self.weight_decay
            param_group['edge_lr'] = self.edge_lr
            param_group['edge_epochs'] = self.edge_epochs
            param_group['edge_weight_decay'] = self.edge_weight_decay