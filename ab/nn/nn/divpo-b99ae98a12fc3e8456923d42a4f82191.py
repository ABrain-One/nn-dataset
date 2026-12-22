import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, s=1, n=3, r=16, m=1
            # e.g. InvertedResidual(32, 32, 32, 1, 1, 1)
            # ... (repeat blocks below)
            nn.Dropout(p=prm.get('dropout', 0.3)),
            # Final convolution before classification
            nn.Conv2d(32, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        # Classifier
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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
            self.optimizer.step()

# Edge-friendly inverted residual block for the pace (params <= 500000)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, kernel_size=3):
        super().__init__()
        self.stride = stride
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        self.exp_channels = in_channels * expand_ratio
        if expand_ratio != 1:
            # Expand
            layers.append(nn.Conv2d(in_channels, self.exp_channels, kernel_size=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(self.exp_channels))
            layers.append(nn.ReLU6(inplace=True))
        # Depthwise conv
        layers.append(nn.Conv2d(self.exp_channels, self.exp_channels, kernel_size, stride=stride, padding=kernel_size//2, groups=self.exp_channels, bias=False))
        layers.append(nn.BatchNorm2d(self.exp_channels))
        layers.append(nn.ReLU6(inplace=True))
        # Project
        layers.append(nn.Conv2d(self.exp_channels, out_channels, kernel_size=1, padding=0, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

# Generate the complete network
def choose_random_hyperparameter():
    hp = {'lr': 0.01, 'momentum': 0.9}
    return hp['lr']

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Builder:
    def __init__(self, prm):
        self.prm = prm

    def train_setup(self, net):
        device = torch.device('cpu')  # Simulate a device for export
        net.train_setup(self.prm.copy())
        net.device = device

    def build(self):
        net = Net(
            in_shape=(3, 32, 32),
            out_shape=(100,),
            prm=self.prm.copy(),
            device=torch.device('cpu')
        )
        weight_count = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f"Weight count: {weight_count}")
        self.train_setup(net)

        # Target total params <= 500000
        while weight_count > 500000:
            # Remove blocks or make them smaller
            for module in net.modules():
                if isinstance(module, InvertedResidual):
                    # Remove or reduce one block
                    net._modules.pop(module)
                    break
            weight_count = sum(p.numel() for p in net.parameters() if p.requires_grad)
            print(f"Reduced weight count: {weight_count}")

        return net

# Generate the complete model
prm = {'lr': 0.01, 'momentum': 0.9}
builder = Builder(prm)
net = builder.build()

# Output the complete models' code
def supported_hyperparameters():
    return {'lr', 'momentum'}