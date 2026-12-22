import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = Block(32, 32, stride=1)
        self.layer2 = Block(32, 64, stride=2)
        self.layer3 = Block(64, 128, stride=2)
        self.layer4 = Block(128, 256, stride=2)
        self.layer5 = Block(256, 256, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self._last_channels = 256

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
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

    def __repr__(self):
        return "EdgeFriendlyNet"

def check_even(x):
    return x % 2 == 0

def validate_even_numbers(prm):
    for key, value in prm.items():
        if isinstance(value, list) and all(isinstance(item, int) for item in value):
            if not all(check_even(item) for item in value):
                raise ValueError(f"All elements in the list for parameter '{key}' must be even numbers.")

def supported_hyperparameters():
    return {'lr', 'momentum'}

def validate_prm(prm):
    if 'batch_size' in prm:
        value = prm['batch_size']
        if not isinstance(value, int) or value < 1 or value > 128:
            raise ValueError(f"Invalid 'batch_size': {value}. Must be an integer between 1 and 128.")
    if 'epochs' in prm:
        value = prm['epochs']
        if not isinstance(value, int) or value < 1 or value > 100:
            raise ValueError(f"Invalid 'epochs': {value}. Must be an integer between 1 and 100.")
    validate_even_numbers(prm)

def get_model_complexity_info(model, input_size):
    flops = 0
    params = 0
    for v in model.modules():
        if isinstance(v, nn.Conv2d):
            flops += v.kernel_size[0] * v.kernel_size[1] * v.in_channels * v.out_channels
            params += v.weight.numel()
            if v.bias is not None:
                params += v.bias.numel()
        elif isinstance(v, nn.Linear):
            flops += v.in_features * v.out_features
            params += v.weight.numel()
            if v.bias is not None:
                params += v.bias.numel()
    flops *= input_size[0] * input_size[2] * input_size[3]
    return flops, params

def create_model(in_shape, out_shape, prm):
    validate_prm(prm)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    flops, params = get_model_complexity_info(model, in_shape[1:])
    assert params <= 500000, 'The total number of parameters should be less or equal to 500000'
    return model