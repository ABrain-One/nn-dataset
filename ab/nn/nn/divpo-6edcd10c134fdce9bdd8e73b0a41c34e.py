import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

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
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_best_hyperparams(self, trial):
        # Use learning rate in [1e-4, 1e-3]
        lr = trial.suggest_float('lr', 1e-4, 1e-3, log=True)
        # Momentum in [0.8, 0.999]
        momentum = trial.suggest_float('momentum', 0.8, 0.999)
        return {'lr': lr, 'momentum': momentum}

    def get_hyperparam_space(self):
        # Define Optuna-compatible study.suggest_float() ranges
        return {'lr': (1e-4, 1e-3, 'log'), 'momentum': (0.8, 0.999)}

    def get_input_shape(self):
        # Use (batch, channels, height, width) for CIFAR-10
        return (1, 3, 32, 32)

    def get_model_size(self):
        return self.count_params()

    def get_latency(self, input_size):
        # Estimate edge-friendly latency with typical overheads
        dummy_input = torch.randn(*input_size, device=self.device)
        return self.profile_latency(dummy_input)

    def profile_latency(self, input_tensor):
        # Profile average latency for 5 forward passes on CPU
        self.to('cpu')
        latency_list = []
        self.eval()
        with torch.no_grad():
            for _ in range(5):
                start_time = torch.cuda.Event(enable_timing=True)
                end_time = torch.cuda.Event(enable_timing=True)
                start_time.record()
                self(input_tensor)
                end_time.record()
                torch.cuda.synchronize()
                latency_list.append(start_time.elapsed_time(end_time))
        return sum(latency_list) / len(latency_list)

    def profile_memory(self, input_size, device='cpu'):
        # Profile memory usage for forward pass on specified device
        self.to(device)
        input_tensor = torch.randn(*input_size, device=device)
        memory_before = torch.cuda.max_memory_allocated(device) if device == 'cuda' else 0
        self.forward(input_tensor)
        memory_after = torch.cuda.max_memory_allocated(device)
        return memory_after - memory_before

    def profile_memory_backward(self, input_size, device='cpu'):
        # Profile memory usage for forward + backward pass on specified device
        self.to(device)
        input_tensor = torch.randn(*input_size, requires_grad=True, device=device)
        memory_before = torch.cuda.max_memory_allocated(device) if device == 'cuda' else 0
        self.train()
        outputs = self(input_tensor)
        outputs.mean().backward()
        memory_after = torch.cuda.max_memory_allocated(device)
        return memory_after - memory_before

    def profile_peak_memory(self, input_size, device='cpu'):
        # Profile peak memory usage for forward pass on specified device
        self.to(device)
        input_tensor = torch.randn(*input_size, device=device)
        self.eval()
        with torch.no_grad():
            torch.cuda.reset_peak_memory_stats()
            self(input_tensor)
            peak_memory = torch.cuda.max_memory_allocated(device)
        return peak_memory

    def profile_peak_memory_backward(self, input_size, device='cpu'):
        # Profile peak memory usage for forward + backward pass on specified device
        self.to(device)
        input_tensor = torch.randn(*input_size, requires_grad=True, device=device)
        self.train()
        outputs = self(input_tensor)
        outputs.mean().backward()
        peak_memory = torch.cuda.max_memory_allocated(device)
        return peak_memory