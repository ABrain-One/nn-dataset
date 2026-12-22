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
        self.in_channels = in_channels
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout_rate = prm.get('dropout', 0.3)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))  # Fixed size for edge-friendly design
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (6, 6))
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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
        return self.learning_rate

    def get_momentum(self, prm):
        return self.momentum

    def get_dropout(self, prm):
        return self.dropout_rate

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net.to(device), prm

def get_input_channels(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def get_output_channels(in_shape):
    return 32  # Standard value for this model

def estimate_latency(net, in_shape, out_shape, prm):
    device = next(net.parameters()).device
    dummy_input = torch.randn(in_shape).to(device)
    return len(list(net(dummy_input).detach()))

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def get_hyperparameters(net):
    return {
        'lr': net.get_learning_rate(prm={}),
        'momentum': net.get_momentum(prm={}),
        'dropout': net.get_dropout(prm={})
    }

def design_model(in_shape, out_shape, prm):
    in_channels = get_input_channels(in_shape)
    params_limit = 500000

    # Design choices based on analysis of the dataset and constraints
    use_batchnorm = True
    use_seperate_bn_per_branch = False
    use_bottleneck = False
    use_prelu = False
    use_dense_blocks = False

    if in_channels * 4 <= 32:  # Channel growth is too slow, use smaller initial channels
        first_channels = in_channels * 2
    else:
        first_channels = in_channels

    if first_channels > 16:  # Avoid bottleneck blocks due to high input/output channels
        use_bottleneck = False

    if use_bottleneck and use_seperate_bn_per_branch:
        block_fn = lambda in_c, out_c, stride=1, expand_ratio=4: DenseBlock(
            in_c, out_c, stride=stride, expand_ratio=expand_ratio,
            use_batchnorm=use_batchnorm, use_prelu=use_prelu
        )
    elif use_bottleneck:
        block_fn = lambda in_c, out_c, stride=1, expand_ratio=4: DenseBlock(
            in_c, out_c, stride=stride, expand_ratio=expand_ratio,
            use_batchnorm=use_batchnorm, use_prelu=False
        )
    elif use_seperate_bn_per_branch:
        block_fn = lambda in_c, out_c, stride=1, expand_ratio=4: DenseBlock(
            in_c, out_c, stride=stride, expand_ratio=expand_ratio,
            use_batchnorm=True, use_prelu=False
        )
    else:
        block_fn = lambda in_c, out_c, stride=1, expand_ratio=4: DenseBlock(
            in_c, out_c, stride=stride, expand_ratio=expand_ratio,
            use_batchnorm=use_batchnorm, use_prelu=use_prelu
        )

    layers = []
    in_channels = first_channels
    layers.append(nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False))

    # Build the block structure with channel growth
    out_channels = in_channels
    while out_channels < 32 and len(layers) < 20:  # 20 blocks max (CIFAR-10 block limit)
        for _ in range(2):
            if len(layers) >= 20:  # Stop if block count exceeds limit
                break

            stride = 2 if out_channels // 2 < in_channels else 1
            if use_bottleneck:
                out_channels_bottleneck = out_channels // 2
                out_channels = out_channels_bottleneck * expand_ratio
                layers.append(block_fn(in_channels, out_channels_bottleneck, stride, expand_ratio))
            else:
                out_channels_branch = out_channels
                layers.append(block_fn(in_channels, out_channels_branch, stride))
            in_channels = out_channels

        if len(layers) < 20:
            layers.append(nn.BatchNorm2d(in_channels))
            layers.append(nn.ReLU(inplace=True))

    # Final block and classifier
    final_channels = in_channels
    layers.append(nn.AvgPool2d(kernel_size=8))
    final_channels = in_channels * 2  # Assuming double channels for final block
    layers.append(nn.Conv2d(final_channels, out_channels, kernel_size=1, bias=False))
    layers.append(nn.BatchNorm2d(out_channels))