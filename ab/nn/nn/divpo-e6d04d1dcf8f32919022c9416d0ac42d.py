import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(64)
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(128)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(256)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        x = self.stem(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

parameters = {
    'lr': 0.03,
    'momentum': 0.9,
    'weight_decay': 0.0005,
    'dropout': 0.2
}

def train_setup(net, prm):
    criterion = nn.CrossEntropyLoss()
    optimizer_l2 = torch.optim.SGD(
        net.parameters(),
        lr=prm['lr'],
        momentum=prm['momentum'],
        weight_decay=prm['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer_l2, milestones=[100], gamma=0.1)
    dropout_p = prm['dropout']
    for param in net.parameters():
        if isinstance(param, torch.nn.Conv2d):
            param.weight.data.normal_(0, 0.9)
            if param.bias is not None:
                param.bias.data.zero_()
    for name, layer in net._modules.items():
        if isinstance(layer, nn.BatchNorm2d):
            layer.weight.data.fill_(1)
            layer.bias.data.zero_()
    net.train()
    return criterion, optimizer_l2, scheduler, dropout_p

def learn(net, train_data, prm):
    criterion, optimizer, scheduler, dropout_p = train_setup(net, prm)
    for inputs, labels in train_data:
        optimizer.zero_grad()
        if dropout_p > 0:
            keep_prob = 1 - dropout_p
            noise = torch.Tensor(inputs.size()).uniform_(0, 1)
            inputs = inputs * keep_prob + (noise > keep_prob).float()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3)
        optimizer.step()
        scheduler.step()

def select_best_model(train_data, prm):
    best_err = 100
    for _ in range(5):
        net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
        for epoch in range(50):
            learn(net, train_data, prm)
        val_err = evaluate(net, val_data)
        if val_err < best_err:
            best_err = val_err
            best_net = net
        for p in best_net.parameters():
            p.requires_grad = False
    return best_net