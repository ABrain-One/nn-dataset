import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_dim = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.skip = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.skip(x)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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
            self.optimizer.step()

    def get_complexity(self):
        return get_nn_complexity_params(self, w_bits=8, a_bits=8, p_idx=0, inference=False)

def get_nn_complexity_params(module, w_bits, a_bits, p_idx, inference):
    total_params = 0
    total_macs = 0
    total_bits = 0

    for layer in module.children():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            weight_params = layer.weight.numel()
            bias_params = layer.bias.numel() if layer.bias is not None else 0
            total_params += weight_params + bias_params

            if not inference:
                # Calculate MACs for forward pass
                input_size = layer.in_features if isinstance(layer, nn.Linear) else layer.in_channels * layer.out_channels * layer.kernel_size[0] * layer.kernel_size[1]
                output_size = layer.out_features if isinstance(layer, nn.Linear) else layer.out_channels
                macs = input_size * output_size
                total_macs += macs

                # Calculate bits for weights and activations
                weight_bits = weight_params * w_bits
                activation_bits = 0
                if p_idx == 0:
                    activation_bits = layer.in_features * a_bits
                elif p_idx == 1:
                    activation_bits = layer.out_features * a_bits
                total_bits += weight_bits + activation_bits

        if isinstance(layer, Block):
            # Recursive call for the block to calculate its parameters and MACs
            block_params, block_macs, block_bits = get_nn_complexity_params(layer, w_bits, a_bits, p_idx, inference)
            total_params += block_params
            total_macs += block_macs
            total_bits += block_bits

    return total_params, total_macs, total_bits