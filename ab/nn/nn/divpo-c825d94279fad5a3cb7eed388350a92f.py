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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.fc1 = nn.Linear(32 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self.to(device)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_memory_breakdown(self):
        total_params = 0
        total_flops = 0
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                total_params += m.weight.numel()
                total_flops += m.weight.numel() * m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
        return total_params, total_flops

    def get_param_count(self):
        return self.count_params()

    def get_flops(self):
        total_flops = 0
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                total_flops += m.weight.numel() * m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
        return total_flops

    def get_latency(self, input_size):
        input_size = (1, 3, 32, 32)  # (B, C, H, W) for CIFAR-10
        with torch.no_grad():
            # Warmup
            dummy_input = torch.randn(*input_size).to(self.device)
            self.forward(dummy_input)
            # Measure forward pass latency
            latency = torch.jit.trace(self, dummy_input).forward(dummy_input).mean().item()
        return latency

    def get_best_lr(self, prm):
        lr_values = [0.001, 0.0001, 0.00001, 0.000001]
        best_lr = None
        best_loss = float('inf')
        for lr in lr_values:
            self.optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=prm.get('momentum', 0.9))
            loss = self.train_loop(prm, train_data)
            if loss < best_loss:
                best_loss = loss
                best_lr = lr
        return best_lr

    def train_loop(self, prm, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()
        return loss.item()

    def get_best_dropout(self, prm):
        best_dropout = None
        best_loss = float('inf')
        for dropout in [0.2, 0.3, 0.4, 0.5]:
            setattr(self.dropout, 'p', dropout)
            loss = self.train_loop(prm, train_data)
            if loss < best_loss:
                best_loss = loss
                best_dropout = dropout
        return best_dropout

    def get_best_momentum(self, prm):
        best_momentum = None
        best_loss = float('inf')
        for momentum in [0.8, 0.9, 0.95, 0.99]:
            prm['momentum'] = momentum
            loss = self.train_loop(prm, train_data)
            if loss < best_loss:
                best_loss = loss
                best_momentum = momentum
        return best_momentum

    def get_best_batch_size(self, prm):
        best_batch_size = None
        best_loss = float('inf')
        batch_sizes = [64, 128, 256, 512]
        for batch_size in batch_sizes:
            prm['batch_size'] = batch_size
            loss = self.train_loop(prm, train_data)
            if loss < best_loss:
                best_loss = loss
                best_batch_size = batch_size
        return best_batch_size

    def optimize(self, prm, train_data):
        self.train_setup(prm)
        best_lr = self.get_best_lr(prm)
        best_dropout = self.get_best_dropout(prm)
        best_momentum = self.get_best_momentum(prm)
        best_batch_size = self.get_best_batch_size(prm)
        prm.update({'lr': best_lr, 'dropout': best_dropout, 'momentum': best_momentum, 'batch_size': best_batch_size})
        return prm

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
            loss = self.criteria