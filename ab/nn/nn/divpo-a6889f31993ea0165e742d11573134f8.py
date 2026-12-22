import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from input shape
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(self.in_channels, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(256 * 6 * 6, self.num_classes)
        
        self._create_optimizer(prm)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
            weight_decay=prm.get('weight_decay', 0.0005)
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def _create_optimizer(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def __repr__(self):
        return f'Net(in_channels={self.in_channels}, num_classes={self.num_classes})'

def check_trace(m):
    return m

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    model = check_trace(model)
    print(model)
    _ = model.forward(torch.rand(1, *in_shape))
    return model

def best_model():
    model_class = Net
    return model_class

def supported_hyperparameters():
    return {'lr', 'momentum'}

def find_best_learning_rate(model, train_data, device):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    
    def scheduler_step(epoch):
        if epoch % 3 == 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.9
        optimizer.step()
    
    model.train()
    for epoch in range(10):
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3)
            optimizer.step()
            scheduler_step(epoch)
    
    return model