import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        
        self.stem = nn.Sequential(
            Block(in_channels, 32, 3, padding=1),
            Block(32, 32, 3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(32, 64, 3, padding=1),
            Block(64, 64, 3, padding=1),
            nn.MaxPool2d(2, 2)
        )
        
        self.layers = nn.Sequential(
            Block(64, 128, 3, padding=1),
            Block(128, 128, 3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(128, 256, 3, padding=1),
            Block(256, 256, 3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(256, 512, 3, padding=1),
            Block(512, 512, 3, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(512 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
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
            weight_decay=0.0005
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return "VGG-like (32, 64, 128, 256, 512) + 4096"

def check_trace(model, x):
    # Check if model supports torch.jit.trace
    try:
        traced_model = torch.jit.trace(model, x)
        return True, traced_model
    except Exception as e:
        return False, str(e)

def get_model(in_shape, out_shape, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net(in_shape, out_shape, prm, device)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}