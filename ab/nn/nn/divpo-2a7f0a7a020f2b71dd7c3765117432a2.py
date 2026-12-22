import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.expand_ratio = expand_ratio
        hidden_channels = round(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_channels))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1,
                      groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(2, 2),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 32, 1, 2),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(2, 2),
            InvertedResidual(64, 64, 1, 2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.model(x)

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

bound_params = 500000
import numpy as np
import math

class CustomVolume(object):
    def __init__(self, shape):
        self.shape = shape

    def __repr__(self):
        return f'CustomVolume({self.shape})'

class HyperParameterTuner(object):
    def __init__(self, module, volume):
        self.module = module
        self.volume = volume
        self.pruning_fact = 0.42863571351312095
        self.best_err = 1.0

    def forward(self, inp):
        self.module.train()
        try:
            result = self.module(inp)
        except:
            return torch.zeros_like(inp)
        return result

    def loss(self, inp, target):
        output = self.forward(inp)
        loss = F.cross_entropy(output, target)
        return loss

    def update_params(self, prm):
        for k, v in prm.items():
            if k == 'lr':
                self.best_err = 1.0
            if k == 'momentum':
                self.best_err = 1.0

    def learn(self, train_data):
        opt = torch.optim.SGD(self.module.parameters(), lr=0.01, momentum=0.9)
        for _ in range(3):
            for x, y in train_data:
                opt.zero_grad()
                loss = self.loss(x, y)
                loss.backward()
                opt.step()

    def search(self, prm):
        self.update_params(prm)
        self.learn(self.volume)

class SearchSpace(object):
    def __init__(self, prm):
        self.prm = prm
        self.best_err = 1.0

    def add_module(self, name, module):
        self.module = module
        self.hyper_param_tuner = HyperParameterTuner(self.module, CustomVolume(np.random.rand(128, 32, 32)))

    def step(self, target):
        if target == 'loss':
            target = 1.0
        elif target == 'latency':
            target = 0.0
        else:
            target = 0.5
        self.hyper_param_tuner.search(self.prm)
        if self.best_err < target:
            return True
        return False

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_inplace(x):
    if isinstance(x, torch.nn.ReLU6):
        x.inplace = True
    elif isinstance(x, torch.nn.MaxPool2d):
        x.inplace = True

def train_quantize_fuse(model):
    model = torch.quantization.quantize_dynamic(
        model, {torch.nn.ReLU, torch.nn.ReLU6, torch.nn.MaxPool2d}, dtype=torch.qint8)
    model = torch.quantization.fuse_modules(model, [['conv', 'bn', 'relu']], inplace=True)
    return model

def get_model_size(model):
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    return param_size

def get_flops(model, input_size):
    flops = 0
    x = torch.rand(input_size)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    latency = start.elapsed_time(end)
    latency /= 1000
    model(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    peak_mem = torch.cuda.max_memory_allocated()
    peak_mem /= 1024 ** 2
    total_mem = torch.cuda.max_memory_reserved()
    total_mem /= 1024 ** 2
    model = train_quantize_fuse(model)
    flops += model.get_buffer_inference_params()