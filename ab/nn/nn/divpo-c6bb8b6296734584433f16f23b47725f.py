import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1),
            Block(32, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, kernel_size=3, stride=1, padding=1),
            Block(64, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, kernel_size=3, stride=1, padding=1),
            Block(128, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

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
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# This code is part of the template and should not be altered.
def check_hyperparameter(prm):
    for hp in prm:
        assert hp in supported_hyperparameters(), f"Hyperparameter {hp} is not in the list of supported hyperparameters."
    assert 'lr' in prm, "No learning rate provided."
    assert 'momentum' in prm, "No momentum provided."

def validate_shape(in_shape, num_classes):
    assert len(in_shape) == 4, "Expected input shape to have 4 dimensions (batch, channels, height, width)."
    assert in_shape[1] == 3, "Expected 3 channels for RGB images."
    assert num_classes == 100, "Expected 100 classes for CIFAR-100."

def create_model(in_shape, out_shape, prm):
    check_hyperparameter(prm)
    validate_shape(in_shape, out_shape[0])
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    print(model)
    return model

# Computational budget:
def get_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_maximum_memory(model, input_size):
    # Estimate maximum memory usage during forward/backward pass
    # This is an approximate estimation and may not reflect actual memory usage.
    input_tensor = torch.randn(*input_size, device='cuda')
    max_memory = 0
    for _ in range(2):  # Run forward and backward pass
        outputs = model(input_tensor)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        if outputs.requires_grad:
            outputs.sum().backward()
        max_memory = max(max_memory, torch.cuda.max_memory_allocated())
        torch.cuda.empty_cache()
    return max_memory / 1e9  # Convert bytes to GB

def get_flops(model, input_size):
    flops = 0
    input_tensor = torch.randn(*input_size, device='cuda')
    with torch.no_grad():
        flops += profile(model, inputs=(input_tensor,), verbose=False)[0]
    return flops

def get_latency(model, input_size, device):
    model = model.to(device)
    input_tensor = torch.randn(*input_size, device=device)
    with torch.no_grad():
        model(input_tensor)  # Warmup
        torch.cuda.synchronize(device)
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)
        start_time.record()
        model(input_tensor)
        end_time.record()
        torch.cuda.synchronize(device)
    return start_time.elapsed_time(end_time)

def get_runtime(model, input_size, device):
    model = model.to(device)
    input_tensor = torch.randn(*input_size, device=device)
    with torch.no_grad():
        model(input_tensor)  # Warmup
        torch.cuda.synchronize(device)
        start_time = time.time()
        model(input_tensor)
        torch.cuda.synchronize(device)
    return time.time() - start_time

# This code is part of the template and should not be altered.

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model((3, 32, 32), (100,), prm)
    model.train_setup(prm)
    return model, device

def learn(model, train_data, prm):
    model.learn(train_data)
    return model

def model_parameters(model):
    return get_parameter_count(model)

def latency(model, input_size):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return get_latency(model, input_size, device)

def runtime(model, input_size):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return get_runtime(model, input_size, device)

def flops(model, input_size):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return get_flops(model, input_size)

def memory_usage(model, input_size):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return get_maximum_memory(model, input_size)