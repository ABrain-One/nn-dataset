import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_dim = int(in_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, bias=False, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)
        self.skip = (stride == 1) and (in_channels == out_channels)

    def forward(self, x):
        out = self.conv(x)
        if self.skip:
            out += x
        return self.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expansion=6),
            nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU6(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ),
            Block(32, 32, expansion=6),
            nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU6(inplace=True),
                Block(64, 64, expansion=6),
                nn.Sequential(
                    nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(64),
                    nn.ReLU6(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2)
                ),
                Block(64, 64, expansion=6)
            )
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, num_classes)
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
            self.optimizer.step()

    # Edge-friendly latency target: ensure all layer outputs are chw format and use pointwise convs
    _edge_friendly = True
    def conv_block_edge(self, in_channels, out_channels, stride=1, expansion=6):
        hidden_dim = int(in_channels * expansion)
        return nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, bias=False, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
            # Ensure output is in chw format
            nn.AdaptiveAvgPool2d((None, None))
        )

    def replace_children(self, module, hook_fn):
        for child_name in module._modules:
            child = module._modules[child_name]
            if isinstance(child, Block):
                # Replace Block with edge-friendly version
                new_block = self.conv_block_edge(
                    child.conv[0].out_channels,
                    child.conv[3].out_channels,
                    child.stride,
                    child.expansion
                )
                module._modules[child_name] = new_block
                hook_fn(new_block)
            else:
                self.replace_children(child, hook_fn)

    def _create_edge_friendly_version(self):
        # Hook to replace Blocks with edge-friendly versions
        def hook(m):
            self._edge_friendly_blocks.append(m)

        self._edge_friendly_blocks = []
        self.replace_children(self.stem, hook)

    def profile(self):
        if not self._edge_friendly:
            self._create_edge_friendly_version()
        input_size = (32, 3, 32, 32)  # Example input size for profiling
        with torch.no_grad():
            # Run an inference with the edge-friendly blocks to profile
            example_input = torch.randn(*input_size)
            self.forward(example_input)
            total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params