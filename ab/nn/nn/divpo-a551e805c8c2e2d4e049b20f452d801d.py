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
        self.se = SELayer(out_channels, 16)
        self.stride = stride

        self.res_path = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.res_path = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.res_path(x)
        out = self.se(out)
        return out

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)
        
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = self._build_optimizer(prm, self.parameters())

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def _build_optimizer(self, prm, params):
        return torch.optim.SGD(
            params,
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = self.optimizer or self._build_optimizer(prm, self.parameters())

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

# Edge-friendly latency tuning suggestions (try/adjust as needed):
#   - Fewer or smaller layer transitions
#   - Batch norm placement (after activations)
#   - Efficient activation functions (ReLU6, Hardswish)
#   - Inline as few ops as possible (e.g., no pad>0 in convs)
#   - Use pretrained weights to reduce pre/post processing

# Compute the total number of parameters:
def get_model_complexity_info(model, input_size, as_strings=True, print_per_layer_stat=True, as_nested_dict=False):
    # type: (Any, Tuple[int, int, int], bool, bool, bool) -> Tuple[int, List[str]]
    """
    Returns the number of parameters and total operations of the network.
    If as_strings is set to True, the numbers are represented as a string.
    E.g.: '25.1k' instead of 25133.
    """
    # parameters of the model
    params = model.parameters()
    n_params = sum(x.numel() for x in params)
    if as_strings:
        n_params = "{:0.2f}M".format(n_params / 1000000)

    # operations count
    flops = 0
    for v in model.modules():
        if isinstance(v, torch.nn.Conv2d):
            flops += v.in_channels * v.out_channels * v.kernel_size[0] * v.kernel_size[1]
        elif isinstance(v, torch.nn.Linear):
            flops += v.in_features * v.out_features
    if as_strings:
        flops = "{:0.2f}M".format(flops / 1000000)

    if print_per_layer_stat:
        print('Params per layer:')
        for v in model.modules():
            if isinstance(v, torch.nn.Conv2d) or isinstance(v, torch.nn.Linear):
                print("{}({}->{}): {}".format(v.__class__.__name__, v.in_features, v.out_features, v.weight.numel()))
    if as_nested_dict:
        return {
            "params": n_params,
            "flops": flops,
        }
    else:
        return n_params, [flops]

# Estimate the number of parameters:
input_size = (3, 32, 32)  # Example input size for CIFAR-10 (channels, height, width)
model = Net(in_shape=input_size, out_shape=(10,), prm={'lr': 0.01, 'momentum': 0.9}, device=torch.device('cpu'))

#