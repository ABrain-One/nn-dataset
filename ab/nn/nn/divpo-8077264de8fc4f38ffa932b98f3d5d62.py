import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels as per the above guidance
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

    def get_momentum(self, prm):
        return prm.get('momentum', 0.9)

    def get_dropout(self, prm):
        return prm.get('dropout', 0.2)

    def to_onnx(self, path):
        input_shape = (1, self.conv1.in_channels, 32, 32)
        input_tensor = torch.rand(input_shape)
        torch.onnx.export(self, input_tensor, path, export_params=True, opset_version=11, input_names=['input'], output_names=['output'], dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})

    def profile(self, input_size):
        input_dummy = torch.rand(input_size)
        self.eval()
        return torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(
                wait=1,
                warmup=1,
                active=3
            ),
            on_trace_ready=torch.profiler.on_trace_ready(
                functools.partial(self.to_onnx, 'model_trace.onnx')
            ),
            record_shapes=True,
            with_stack=True
        )(self)(input_dummy)

    def get_best_lr(self, prm, valid_data):
        best_acc = 0.0
        best_lr = prm.get('lr', 0.01)
        for _ in range(10):
            self.train_setup(prm)
            for inputs, labels in valid_data:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                self.optimizer.step()
            acc = self.validate(valid_data)
            if acc > best_acc:
                best_acc = acc
                best_lr = self.get_learning_rate(prm)
        return best_lr

    def validate(self, valid_data):
        self.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in valid_data:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total

def supported_hyperparameters():
    return {'lr', 'momentum'}