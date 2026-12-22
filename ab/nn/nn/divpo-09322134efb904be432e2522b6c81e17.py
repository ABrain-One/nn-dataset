import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_conn = stride == 1 and in_channels == out_channels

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
        if self.use_res_conn:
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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1, expand_ratio=2),
            Block(64, 96, stride=2),
            Block(96, 128, stride=1, expand_ratio=4),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (6, 6))
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_one_epoch(model, criterion, optimizer, data_loader, device):
    model.train()
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

def train(prm, model, device, train_data):
    model.train_setup(prm)
    optimizer = model.optimizer
    criterion = model.criteria[0]
    for epoch in range(prm.get('epochs', 1)):
        train_one_epoch(model, criterion, optimizer, train_data, device)
        if epoch % 10 == 0:
            print(f'Epoch {epoch}, Loss: {criterion.item()}')
    return model

def get_input_channel(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def get_output_channels(in_channels, prm):
    return max(int(in_channels * prm.get('depth_mult', 1.0)), 16)

def get_block_channels(in_channels, out_channels, expand_ratio, prm):
    return max(int(in_channels * expand_ratio * prm.get('width_mult', 1.0)), 32)

def generate_even(num, step=2):
    return list(range(0, num + step, step))

def get_hyperparameters(prm):
    return {
        'lr': prm.get('lr', 0.01),
        'momentum': prm.get('momentum', 0.9),
        'weight_decay': prm.get('weight_decay', 0.0005),
        'epochs': prm.get('epochs', 100)
    }

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def get_model_complexity(model, input_size):
    return torchvision.utils.model_complexity(model, input_size)

def check_model_size(model, prm):
    max_params = prm.get('max_params', 500000)
    model_size = get_model_size(model)
    return model_size <= max_params

def generate_model_name(dataset, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    weight_decay = prm.get('weight_decay', 0.0005)
    epochs = prm.get('epochs', 100)
    return f'EdgeNet_{dataset}_LR{lr}_MOM{momentum}_WD{weight_decay}_EPOCHS{epochs}'

def make_model_name(dataset, prm):
    return generate_model_name(dataset, prm)

def get_final_channel_count(in_shape, prm):
    in_channels = get_input_channel(in_shape)
    out_channels = get_output_channels(in_channels, prm)
    block_channels = get_block_channels(in_channels, out_channels, 1.0, prm)
    return block_channels

def get_input_resolution(in_shape):
    return in_shape[2]

def get_block_params(prm):
    return {
        'depth_mult': prm.get('depth_mult', 1.0),
        'width_mult': prm.get('width_mult', 1.0)
    }

def get_block_expand_ratio(in_channels, out_channels, prm):
    block_params = get_block_params(prm)
    return (out_channels / in_channels) ** block_params.get('depth_mult', 1.0)

def get_block_out_channels(in_channels, prm):
    block_params = get_block_params(prm)