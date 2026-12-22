import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 128, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_shape_forward(net, in_shape):
    with torch.no_grad():
        # Use in_shape as (batch, channels, height, width)
        inputs = torch.rand(*in_shape)
        try:
            outputs = net(inputs)
            assert outputs.shape[0] == in_shape[0]
        except Exception as e:
            print(f"Shape error in Net forward: {e}")
            return False
    return True

def train_setup(net, prm, device):
    net.train_setup(prm)
    net.to(device)

def get_learning_rate(net):
    return net.optimizer.param_groups[0]['lr']

def fit_one_epoch(net, train_data, val_data, prm, device, epoch, max_epochs):
    net.train()
    train_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        net.optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    net.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            loss = net.criteria[0](outputs, labels)

            val_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    train_loss = train_loss / len(train_data)
    val_loss = val_loss / len(val_data)
    train_acc = correct / total
    val_acc = correct / total

    print(f'Epoch {epoch+1}/{max_epochs}, Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')

def train(net, train_data, val_data, prm, device, max_epochs=10):
    train_setup(net, prm, device)
    for epoch in range(max_epochs):
        fit_one_epoch(net, train_data, val_data, prm, device, epoch, max_epochs)
    return net

def generate_name():
    return 'efficient_block_explorer_128_dropout02'

def get_best_channels(channels_to_test, train_data, val_data, prm, device):
    best_params = None
    best_acc = 0.0
    for in_channels in channels_to_test:
        net_channels = in_channels
        net_size = 1  # Start with a small network size to control complexity

        # Define the network with the current number of input channels
        net = Net(
            in_shape=(net_channels, 32, 32),
            out_shape=(10,),
            prm={
                'lr': 0.01,
                'momentum': 0.9,
                'weight_decay': 5e-4
            },
            device=device
        )
        prm['dropout'] = 0.2  # Use a dropout rate for training

        # Check if the model parameters are within the limit
        params_count = count_params(net)
        if params_count > 500000:
            continue

        # Generate a unique name for the model based on the block type and input channels
        model_name = generate_name()
        print(f"Training model: {model_name} (Params: {params_count})")

        # Check if the input shape is compatible with the expected shape
        if not check_shape_forward(net, (1, net_channels, 32, 32)):
            continue

        # Train the model for a few epochs