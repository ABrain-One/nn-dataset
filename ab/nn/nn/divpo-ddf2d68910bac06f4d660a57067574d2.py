import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(
            #     Block(32, 32, 3, 1, 1, 1),
            #     Block(32, 32, 3, 1, 1, 1),
            # )
            # ... repeat Block sections above for the specified number of layers ...
            # Final adaptive average pool and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(512, num_classes)
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.to(device)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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

# Edge-friendly inverted residual block (e.g., MobileNetV3-like inverted residual)
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self.conv = nn.Sequential(
            # pointwise
            nn.Conv2d(in_channels, out_channels * expand_ratio, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels * expand_ratio),
            nn.ReLU6(inplace=True),
            # depthwise
            nn.Conv2d(out_channels * expand_ratio, out_channels * expand_ratio, kernel_size=kernel_size, stride=stride, padding=padding, groups=out_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(out_channels * expand_ratio),
            # pointwise
            nn.Conv2d(out_channels * expand_ratio, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

# Calculate the number of layers based on the parameter limits
def calculate_layers(num_blocks, block_size, params):
    # Calculate the number of blocks for each layer
    layer_counts = []
    total_params = 0
    for _ in range(num_blocks):
        block_params = sum(p.numel() for p in Block(32, 32, *block_size).parameters())
        if total_params + block_params > params:
            break
        total_params += block_params
        layer_counts.append(1)
    return layer_counts

# Example configuration with a fixed number of layers for simplicity
NUM_BLOCKS = 10
BLOCK_SIZE = (3, 3, 1, 1)  # kernel_size, stride, padding
MAX_PARAMS = 500000

# Derive the number of layers based on the parameter limit
layer_counts = calculate_layers(NUM_BLOCKS, BLOCK_SIZE, MAX_PARAMS)

# The actual number of layers may exceed the limit due to layer and parameter overhead
# You may need to adjust NUM_BLOCKS or BLOCK_SIZE to fit within the parameter limit
print(f"Selected {len(layer_counts)} blocks with block size {BLOCK_SIZE}")

# The rest of the model (Net class and optional helper blocks) is below this line