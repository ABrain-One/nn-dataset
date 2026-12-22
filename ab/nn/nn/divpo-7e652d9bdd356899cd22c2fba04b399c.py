import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.conv1 = nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels * expansion)
        self.act = nn.ReLU6(inplace=True)

        self.conv2 = nn.Conv2d(in_channels * expansion, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.stride != 1 or self.in_channels != self.out_channels:
            identity = self.downsample(x)

        out += identity
        out = self.act(out)
        return out

    def get_output_shape(self, input_shape):
        batch_size = input_shape[0]
        x = torch.rand(batch_size, self.in_channels, 32, 32)
        output_shape = self.forward(x).shape
        return output_shape

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Handle input shape as per the requirement
        num_classes = out_shape[0]
        self.in_channels = in_channels
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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

def get_train_batch(dataset, device, batch_size=32, shuffle=True):
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    for inputs, labels in dataloader:
        yield inputs.to(device), labels.to(device)

def train_epoch(net, train_data, prm, device):
    net.train_setup(prm)
    for inputs, labels in get_train_batch(train_data, device):
        net.learn(zip(inputs, labels))
    return net

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def get_input_shape(dataset):
    return (3,) + tuple(next(iter(dataset))[0].shape)

def generate_name():
    return 'EdgeEfficient_ResNetBlock'

def get_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model_edge_efficient = Net(in_shape, out_shape, prm, device)
    total_params = sum(p.numel() for p in model_edge_efficient.parameters() if p.requires_grad)
    return total_params, model_edge_efficient