import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, 2, expand_ratio=3),
            Block(32, 32, 1, expand_ratio=3),
        )
        self.layer1 = nn.Sequential(
            Block(32, 32, 1, expand_ratio=3),
            Block(32, 64, 2, expand_ratio=3),
            Block(64, 64, 1, expand_ratio=3),
        )
        self.layer2 = nn.Sequential(
            Block(64, 128, 2, expand_ratio=3),
            Block(128, 128, 1, expand_ratio=3),
        )
        self.layer3 = nn.Sequential(
            Block(128, 256, 2, expand_ratio=3),
            Block(256, 256, 1, expand_ratio=3),
        )
        self.layer4 = nn.Sequential(
            Block(256, 512, 2, expand_ratio=3),
            Block(512, 512, 1, expand_ratio=3),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = None

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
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
            self.optimizer.step()

    def get_complexity(self):
        return self._get_model_complexity(self)

    def _get_model_complexity(self, model):
        total_params = sum(p.numel() for p in model.parameters())
        macs = 0
        for module in model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                macs += module.in_channels * module.out_channels * module.kernel_size[0] * module.kernel_size[1]
        return total_params, macs

    def get_memory_budget(self, input_size):
        input_tensor = torch.zeros(*input_size, device=self.device)
        with torch.no_grad():
            macs, params = self._get_model_complexity(self)
            activation_memory = macs * 4 / (2 ** 30)  # Assuming 32-bit floats
            weight_memory = params * 4 / (2 ** 30)  # Assuming 32-bit floats
            total_memory = activation_memory + weight_memory
        return total_memory

    def get_latency(self, input_size, device):
        input_tensor = torch.zeros(*input_size, device=device)
        with torch.no_grad():
            self.to(device)
            self.eval()
            total_latency = 0
            for module in self.children():
                if isinstance(module, (nn.Conv2d, nn.Linear)):
                    module = module.to(device)
                    input_tensor_copy = input_tensor.clone().to(device)
                    start_time = torch.cuda.Event(enable_timing=True)
                    end_time = torch.cuda.Event(enable_timing=True)
                    start_time.record()
                    _ = module(input_tensor_copy)
                    end_time.record()
                    torch.cuda.synchronize()
                    latency = start_time.elapsed_time(end_time)
                    total_latency += latency
            return total_latency

    def get_best_learning_rate(self, train_data, device, max_attempts=5):
        self.to(device)
        self.train()
        best_lr = 0.01
        best_loss = float('inf')
        for _ in range(max_attempts):
            self.optimizer = torch.optim.SGD(self.parameters(), lr=best_lr)
            for inputs, labels in train_data:
                inputs, labels = inputs.to(device), labels.to(device)
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                loss.backward()
                self.optimizer.step()
                current_loss = loss.item()
                if current_loss < best_loss:
                    best_loss = current_loss
                    best_lr = self.optimizer.param_groups[0]['lr']
        return best_lr

    def get_best_batch_size(self, train_data, device, max_attempts=5):
        self.to(device)
        self.train()
        best_batch_size = 32
        best_loss = float('inf')
        for _ in range(max_attempts):
            for inputs, labels in train_data:
                inputs, labels = inputs.to(device), labels.to(device)
                batch_size = inputs.size(0)
                if batch_size > best_batch_size:
                    continue
                self.optimizer = torch.optim.SGD(self.parameters(), lr=0.01)
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                loss.backward()
                self.optimizer.step()
                current_loss = loss.item()
                if current_loss < best_loss:
                    best_loss = current_