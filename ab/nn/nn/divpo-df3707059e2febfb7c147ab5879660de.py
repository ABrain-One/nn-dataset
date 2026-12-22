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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def from_block(self, block_cls, *args, **kwargs):
        if block_cls is None:
            return self
        block_args = {k: v for k, v in kwargs.items() if k.startswith('block_')}
        kwargs = {k: v for k, v in kwargs.items() if not k.startswith('block_')}
        return block_cls(self.conv1.out_channels, *args, **block_args, **kwargs)

    def get_equivalent_block(self):
        return self.from_block(None, num_layers=1, in_channels=self.conv1.out_channels)

    def fuse_block(self, block):
        if block is None:
            return self
        return self.from_block(block, num_layers=1, in_channels=self.conv1.out_channels)

    def fuse_all_conv(self):
        block = self.get_equivalent_block()
        if block is not self:
            self.conv1 = block.conv1
            self.bn1 = block.bn1
            self.relu = block.relu
            self.maxpool = block.maxpool
            self.avgpool = block.avgpool
            self.classifier = block.classifier
            self.to_deploy()
        return self

    def to_deploy(self):
        self.eval()
        self.conv1 = torch.nn.utils.fuse_conv_bn_eval(self.conv1, self.bn1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            self.classifier[0],
            nn.Flatten(),
            self.classifier[1],
            nn.Flatten(),
        )

    def get_output_shape(self, in_shape):
        return self.forward(torch.zeros(in_shape)).shape

def get_best_hyperparameters(prm, train_data):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    model.to(device)
    optimizer = model.optimizer
    criteria = model.criteria
    best_loss = float('inf')
    best_hyperparameters = {}
    for _ in range(5):
        for group in optimizer.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            weight_decay = group.get('weight_decay', 0.0)
            dropout = prm.get('dropout', 0.2)
            if dropout not in prm:
                prm['dropout'] = dropout
            new_prm = {**prm, 'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay}
            model.learn(train_data)
            val_loss = evaluate_model(model, device, train_data)
            if val_loss < best_loss:
                best_loss = val_loss
                best_hyperparameters = new_prm
    return best_hyperparameters

def evaluate_model(model, device, data_loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    avg_loss = total_loss / len(data_loader)
    accuracy = correct / total
    return avg_loss, accuracy

def train_setup(self, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    self.model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    self.optimizer = torch.optim.SGD(
        self.model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
        weight_decay=prm.get('weight_decay', 0.0005)
    )
    self.criteria = nn.CrossEntropyLoss().to(device)

def learn(self, train_data):
    self.model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        self.optimizer.zero_grad()
        outputs = self.model(inputs)
        loss = self.criteria(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

def train(self, train_data):
    self.train_setup(self.best_hyperparameters)
    self.model.to(self.device)
    for epoch in range(self.epochs):
        learn(self, train_data)
        val_loss, val_acc = evaluate_model(self.model, self.device, self.val_data)
        print(f'Epoch {epoch+1}/{self.epochs} - Loss: {val_loss} Acc: {val_acc}')