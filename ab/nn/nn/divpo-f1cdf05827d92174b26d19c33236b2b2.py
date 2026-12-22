import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden guide
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_efficiency(model):
    return len(list(model.children())) <= 5  # Target average chain length under 5

def train_throughput(model, batch_size):
    in_shape = torch.rand(batch_size, *model.in_channels, 32, 32).shape
    return model(torch.rand(*in_shape)).argmax(dim=1).detach().numel() == 10  # Target single-label classification

def train_latency(model, in_shape):
    return all(dim == 4 for dim in in_shape)  # Target channels-first input shape for optimal edge latency

def compile_model(in_shape, out_shape, prm):
    device = torch.device('cpu')  # Edge devices prefer pure FP32 for latency
    bound_shape = (1, *in_shape[2:], 3)  # Standardize to channels-first (1, H, W, 3) for input compatibility
    max_params = 500000  # Target total parameter count
    device_throughput = 30.0  # Target images/sec throughput for edge-friendly 5ms latency
    device_flops = device_throughput * sum(dim * dim for dim in in_shape[2:]) * 3  # Target flops for efficient edge inference

    candidate_generator = lambda: Net(bound_shape, out_shape, prm, device)
    while True:
        model = candidate_generator()
        params = model.count_params()
        if params > max_params:
            raise ValueError(f'Total parameter count ({params}) exceeds limit ({max_params})')
        if not train_efficiency(model):
            continue  # Target average chain length <= 5 for edge-friendly latency
        for _ in range(3):  # Iterate to find the most performant model within the parameter budget
            in_channels = model.in_channels[1] if isinstance(model.in_channels, tuple) else model.in_channels
            channels = [32, 32 * (1 + (model.in_channels[0] == 3)), 64, 64]  # Select channel counts that converge to 64
            in_channels = channels[channels.index(in_channels) + 1] if in_channels in channels else channels[-1]
            in_shape = (1, in_channels, *in_shape[2:])  # Scale up the input channels for deeper models
            model = candidate_generator()
            if model.in_channels[1] != in_channels or params > max_params:
                break  # Scale up if input channels change, break if over budget
            params = model.count_params()
            if not train_throughput(model, batch_size=1) or not train_latency(model, in_shape):
                break  # Target throughput and latency for optimal edge performance
            if torch.nn.Sequential(*list(model.children())).count_parameters() > params:
                break  # Prevent breaking out of the loop with an empty model
        flops = sum(in_channels * out_channels * 2 for in_channels, out_channels in model.named_parameters() if
                    'weight' in name)  # Estimate FLOPS for edge inference
        if flops > device_flops:
            break  # Target FLOPS below the device's throughput limit for efficient edge inference
        if torch.nn.Sequential(*list(model.children())).count_parameters() > params:
            break  # Prevent breaking out of the loop with an empty model
        if params < max_params and params <= params * (device_flops / flops) < max_params:
            break  # Scale up params to fit within the budget with the most efficient edge configuration
        if params < max_params and not model.learn(list(map(lambda x: (torch.zeros(in_shape), torch.zeros(1)), [(in_shape, torch.zeros(1))]))):
            break  # Scale up if the model can be trained without errors
        if params < max_params and not model.forward(torch.zeros(in_shape)):
            break  # Scale up if the model can be run without errors
        in_channels = model.in_channels[1] if isinstance(model.in_channels, tuple) else model.in_channels
        channels = [32, 32 * (1 + (model.in_channels[0] == 3)), 64, 64]  # Select channel counts that converge to 64
        in_channels = channels[channels.index(in_channels) + 1] if in_channels in channels else channels[-1]
        in_shape = (1, in_channels, *in_shape[2:])  # Scale up the input channels for deeper models

    prm = prm.copy()
    prm.setdefault('dropout', 0.2)  # Target dropout for edge-friendly training stability
    prm.setdefault('weight_decay', 0.0005)  # Target weight decay for edge-friendly generalization
    return model.to(device).train_setup(prm)