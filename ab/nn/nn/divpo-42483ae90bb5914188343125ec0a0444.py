import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(model, prm):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.train_setup(prm)
    model.to(device)
    return model, device

def get_learning_rate(model):
    return model.optimizer.param_groups[0]['lr']

def train_loop(model, train_data, prm):
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        model.optimizer.step()

def create_model(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    prm = {'lr': 0.01, 'momentum': 0.9}  # use this or a similar default set by the dataset
    model = train_setup(model, prm)[0]
    model.to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    return model

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def infer_shape(model):
    batch_size = 1
    channels = 3
    height = 32
    width = 32
    return [batch_size, channels, height, width]

def get_equivalent_params(model):
    return sum(p.numel() for p in model.parameters())

def get_flops(model, input_shape):
    flops = 0
    input_data = torch.randn(input_shape)
    # Warm-up
    _ = model(input_data)
    flops += sum([p.numel() for p in model.parameters()])
    # Measure actual FLOPS
    flops_counter = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/tmp'),
        record_shapes=True,
        with_stack=True
    )
    with flops_counter:
        _ = model(input_data)
    # Convert to GFLOPS
    total_flops = flops_counter.total_average().cpu_time * 1e-9
    return total_flops

def get_latency(model, input_shape, device):
    model = model.to(device)
    input_data = torch.randn(input_shape).to(device)
    latency = 0.0
    with torch.no_grad():
        model.eval()
        for _ in range(3):
            start_time = torch.cuda.Event(enable_timing=True)
            end_time = torch.cuda.Event(enable_timing=True)
            start_time.record()
            _ = model(input_data)
            end_time.record()
            torch.cuda.synchronize()
            latency += start_time.elapsed_time(end_time)
    return latency / 3

def edge_friendly_latency(model, input_shape):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return get_latency(model, input_shape, device)

def edge_friendly_flops(model, input_shape):
    return get_flops(model, input_shape)

def edge_friendly_memory(model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_shape = infer_shape(model)
    input_data = torch.randn(input_shape).to(device)
    memory_usage = 0
    with torch.no_grad():
        model.eval()
        for _ in range(3):
            memory_before = torch.cuda.memory_allocated(device)
            _ = model(input_data)
            memory_after = torch.cuda.memory_allocated(device)
            memory_usage += memory_after - memory_before
    return memory_usage / 3

def edge_friendly_params(model):
    return get_model_size(model)

def edge_friendly_equivalent_params(model):
    return get_equivalent_params(model)

def edge_friendly_max_gradient_value(model):
    max_value = 0.0
    for p in model.parameters():
        max_value = max(max_value, p.abs().max().item())
    return max_value

def edge_friendly_min_gradient_value(model):
    min_value = float('inf')
    for p in model.parameters():
        min_value = min(min_value, p.abs().min().item())
    return min_value