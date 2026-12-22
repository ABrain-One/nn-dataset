import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer1 = Block(32, 32)
        self.layer2 = nn.Sequential(
            Block(32, 64, stride=2),
            Block(64, 64)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128)
        )
        self.layer4 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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

    def __add__(self, other):
        return sum(self.parameters()) + sum(other.parameters())

def check_trace_support(model, inputs):
    try:
        trace_model = torch.jit.trace(model, inputs)
        return True, trace_model
    except Exception as e:
        return False, str(e)

def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def get_flops(model, input_size):
    flops = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            flops += m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
            flops += m.out_channels
        elif isinstance(m, nn.Linear):
            flops += m.in_features * m.out_features
            flops += m.out_features
    return flops * input_size[1] * input_size[2] * input_size[3]

def create_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    input_size = (1, in_shape[1], 32, 32)
    inputs = torch.randn(input_size)
    traceable, error = check_trace_support(model, inputs)
    if not traceable:
        raise RuntimeError(f"Model is not traceable. Error: {error}")
    return model

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def get_params_flops_size(model, in_shape, input_size):
    model = create_model(in_shape, (1,), prm={}, device='cpu')
    params = get_parameter_count(model)
    flops = get_flops(model, input_size)
    size = get_model_size(model)
    return params, flops, size