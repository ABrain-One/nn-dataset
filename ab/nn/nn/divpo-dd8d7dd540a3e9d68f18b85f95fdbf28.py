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
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2)
        self.layer2 = self.make_layer(32, 64, 2, stride=2)
        self.layer3 = self.make_layer(64, 128, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            momentum=prm.get('momentum', 0.9)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Hyperparameters
lr = 0.01
momentum = 0.9

# Dummy data for shape analysis (channels-first)
in_shape = (3, 32, 32)
out_shape = (10,)
device = torch.device('cpu')

# Generate the model (must be under parameter count and use in_shape correctly)
def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def train_setup(model, prm):
    model.train_setup(prm)
    return model

def get_best_channels(input_size, prm):
    in_channels_choices = [32, 64, 128]
    best_channels = None
    best_size = 500000
    for in_channels in in_channels_choices:
        model = Net(in_shape, out_shape, prm, device)
        model.layer1 = model.make_layer(3, in_channels, 2)
        model.layer2 = model.make_layer(in_channels, in_channels * 2, 2, stride=2)
        model.layer3 = model.make_layer(in_channels * 2, in_channels * 4, 2, stride=2)
        model_size = get_model_size(model)
        if model_size <= best_size:
            best_size = model_size
            best_channels = in_channels
    return best_channels

def create_model(in_shape, out_shape, prm):
    best_channels = get_best_channels(in_shape, prm)
    model = Net(in_shape, out_shape, prm, device)
    model.layer1 = model.make_layer(3, best_channels, 2)
    model.layer2 = model.make_layer(best_channels, best_channels * 2, 2, stride=2)
    model.layer3 = model.make_layer(best_channels * 2, best_channels * 4, 2, stride=2)
    model = train_setup(model, prm)
    return model

# Generate the final model
model = create_model(in_shape, out_shape, {'lr': lr, 'momentum': momentum})