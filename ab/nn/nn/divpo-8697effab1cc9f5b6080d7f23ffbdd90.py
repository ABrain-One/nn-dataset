import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.norm = nn.BatchNorm2d(in_channels)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            Block(128),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Dropout(p=0.5),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes),
        )

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_pruning_strategies():
        return ['unstructured-0.0']

    def supported_pruning_dimensions():
        return ['weight']

    def supported_pruning_rates():
        return [0.0]

    def supported_quantization_strategies():
        return ['symmetric']

    def supported_quantization_bits():
        return [8]

    def supported_quantization_format():
        return 'int8'

    def supported_quantization_config():
        return {'bits': 8, 'format': 'int8', 'per_channel': False, 'channel_axis': -1}

    def supported_quantization_ops():
        return ['Conv2d', 'BatchNorm2d']

    def supported_mixed_precision_config():
        return 'torchscript'

    def supported_mixed_precision_format():
        return 'torchscript'

    def supported_mixed_precision_bits():
        return [32, 16]

    def supported_mixed_precision_ops():
        return ['Conv2d', 'Linear', 'BatchNorm2d', 'ReLU', 'Add', 'Mul']

    def supported_mixed_precision_types():
        return ['torchscript']

    def supported_mixed_precision_format():
        return 'torchscript'

    def supported_mixed_precision_ops():
        return ['Conv2d', 'Linear', 'BatchNorm2d', 'ReLU', 'Add', 'Mul']

    def supported_mixed_precision_types():
        return ['torchscript']

    def supported_mixed_precision_format():
        return 'torchscript'

    def supported_mixed_precision_ops():
        return ['Conv2d', 'Linear', 'BatchNorm2d', 'ReLU', 'Add', 'Mul']

    def supported_mixed_precision_types():
        return ['torchscript']

    def supported_mixed_precision_format():
        return 'torchscript'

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
            self.optimizer.step()

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_mixed_precision_types():
        return ['torchscript']

    def supported_mixed_precision_format():
        return 'torchscript'

    def supported_mixed_precision_ops():
        return ['Conv2d', 'Linear', 'BatchNorm2d', 'ReLU', 'Add', 'Mul']

    def supported_quantization_strategies():
        return ['symmetric']

    def supported_quantization_bits():
        return [8]

    def supported_quantization_format():
        return 'int8'

    def supported_quantization_config():
        return {'bits': 8, 'format': 'int8', 'per_channel': False, 'channel_axis': -1}

    def supported_quantization_ops():
        return ['Conv2d', 'BatchNorm2d']