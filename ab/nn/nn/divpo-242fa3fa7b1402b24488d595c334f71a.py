import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2)
        )
        self.layer1 = Block(128, 128)
        self.layer2 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.layer3 = nn.Sequential(
            Block(256, 512, stride=2),
            Block(512, 512)
        )
        self.layer4 = nn.Sequential(
            Block(512, 512, stride=2),
            Block(512, 512)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
        )

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.interpolate(x, size=(32, 32), mode='bilinear', align_corners=False)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __add__(self, other):
        return sum(self.parameters()) + sum(other.parameters())

# Calculate total parameters
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_trace(model, x):
    try:
        return torch.jit.trace(model, x)
    except:
        return None

def get_best_channels(x, prm, device):
    channels = [32, 64, 128, 256, 512]
    best_params = 500000
    best_model = None

    for c32 in channels:
        for c64 in channels:
            for c128 in channels:
                for c256 in channels:
                    for c512 in channels:
                        if (c32 + c64 + c128 + c256 + c512) * 6 * 6 <= 500000:
                            model = Net(in_shape=[3, 32, 32], out_shape=[100], prm=prm, device=device)
                            model.layer1 = Block(in_channels=c32, out_channels=c32)
                            model.layer2 = Block(in_channels=c32, out_channels=c64, kernel_size=3, stride=2)
                            model.layer3 = Block(in_channels=c64, out_channels=c128, kernel_size=3, stride=2)
                            model.layer4 = Block(in_channels=c128, out_channels=c256, kernel_size=3, stride=2)
                            model.classifier = nn.Linear((c256 + 1) * 6 * 6, 100)

                            params = count_parameters(model)
                            if params <= best_params:
                                x_trace = x.clone().to(device).unsqueeze(0)
                                trace = check_trace(model, x_trace)
                                if trace is not None:
                                    best_params = params
                                    best_model = trace
    return best_model