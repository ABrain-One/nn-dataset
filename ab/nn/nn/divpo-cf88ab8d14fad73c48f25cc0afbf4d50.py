import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.stride = stride
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

    def fuse_conv_bn(self, conv, bn):
        # Fuse Conv and BN
        w = conv.weight.clone()
        conv.weight.data.copy_(bn.weight.view(conv.out_channels, 1, 1, 1) * (w / bn.running_var.view(conv.out_channels, 1, 1, 1).sqrt()))
        b = bn.bias - bn.running_mean * bn.weight / bn.running_var
        conv.bias.data.copy_(b)
        return conv

    def fuse(self):
        self.conv[1] = self.fuse_conv_bn(self.conv[1], self.conv[1].bn)
        self.conv[3] = self.fuse_conv_bn(self.conv[3], self.conv[3].bn)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.in_channels = 32
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, self.in_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU6(inplace=True),
            Block(self.in_channels, self.in_channels, expand_ratio=3),
            Block(self.in_channels, self.in_channels, expand_ratio=3),
            nn.MaxPool2d(2, 2),
        )
        self.layers = nn.Sequential(
            Block(self.in_channels, self.in_channels, expand_ratio=3),
            Block(self.in_channels, self.in_channels, expand_ratio=3),
            Block(self.in_channels, self.in_channels, expand_ratio=3),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(self.in_channels * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005),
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(in_shape, prm, device):
    net = Net(in_shape, (32,), prm, device)
    dummy_input = torch.rand(in_shape).to(device)
    prm['weight_decay'] = 0.0005
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=prm.get('weight_decay', 0.0005))
    trainer = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3, verbose=False)
    max_params = 500000
    best_channels = 32
    for channels in range(32, 0, -1):
        net.in_channels = channels
        net.stem[-1] = Block(channels, channels, expand_ratio=3)
        net.to(device)
        params = count_params(net)
        if params > max_params:
            break
        best_channels = channels
        train_data = [((dummy_input,), torch.randint(0, 32, (1,))) for _ in range(100)]
        net.train_setup(prm)
        for epoch in range(10):
            net.learn(train_data)
            lr = optimizer.param_groups[0]['lr']
            trainer.step(lr, 0)
            trainer.update_metrics({})
        if count_params(net) <= max_params:
            break
    return best_channels

def generate_unique_model(in_shape, out_shape, prm, device):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
    best_channels = get_best_channels((in_channels, 32, 32), prm, device)
    return Net(in_shape, out_shape, prm, device)

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}