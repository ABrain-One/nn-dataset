import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

    def get_input_resolution(self):
        # Dummy forward pass to get the output spatial dimensions
        x = torch.zeros(1, self.in_channels, 32, 32, device=self.device)
        with torch.no_grad():
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            _, _, H, W = x.shape
        return H, W

    def get_equivalent_layer(self, in_channels, out_channels, stride, kernel_size):
        # Equivalent layer with same output channels and stride as the first conv in the block
        return nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=False
        )

    def forward_with_fixed_input_resolution(self, x):
        # Fixed input resolution: 32x32 (CIFAR-10)
        return self(x)

    def get_activation_fn(self, name):
        # Return the activation function by name
        if name == 'relu':
            return nn.ReLU(inplace=True)
        elif name == 'prelu':
            return nn.PReLU()
        elif name == 'selu':
            return nn.SELU(inplace=True)
        else:
            raise ValueError(f"Unsupported activation function {name}")

    def get_equivalent_block(self, in_channels, out_channels, stride, kernel_size, act_name):
        # Equivalent block with same output channels and stride as the first conv in the block
        activation_fn = self.get_activation_fn(act_name)
        return nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            activation_fn
        )

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self):
        for param in self.parameters():
            param.requires_grad = True

    def get_state_dict(self):
        return self.state_dict()

    def load_state_dict(self, state_dict):
        self.load_state_dict(state_dict)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train_setup(prm)
    return model, device

def get_equivalent_block(in_channels, out_channels, stride, kernel_size, act_name):
    model = Net(in_shape=(3, 32, 32), out_shape=(out_channels,), prm={}, device=None)
    return model.get_equivalent_block(in_channels, out_channels, stride, kernel_size, act_name)

def get_equivalent_layer(in_channels, out_channels, stride, kernel_size):
    model = Net(in_shape=(3, 32, 32), out_shape=(out_channels,), prm={}, device=None)
    return model.get_equivalent_layer(in_channels, out_channels, stride, kernel_size)

def check_equivalent(src_layer, tgt_block):
    src_weight = src_layer.weight.detach()
    tgt_weight = tgt_block[0].weight.detach()
    return torch.allclose(src_weight, tgt_weight, atol=1e-3, rtol=1e-3)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_input_resolution(model):
    # Dummy input to mimic CIFAR-10 (32x32)
    x = torch.zeros(1, 3, 32, 32)
    return model.get_input_resolution(x)

def forward(model, x):
    return model.forward_with_fixed_input_resolution(x)

def get_activation_fn(name):
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={}, device=None)
    return model.get_activation_fn(name)

def equivalent_block_test(src_block, tgt_block, in_channels, out_channels, stride, kernel_size, act_name):
    src_layer = src_block[0]
    tgt_block = get_equivalent_block(in_channels, out_channels, stride, kernel_size, act_name)
    return check_equivalent(src_layer, tgt_block)

def equivalent_layer_test(src_layer, tgt_layer, in_channels, out_channels, stride, kernel_size):
    tgt_layer = get_equivalent_layer(in_channels, out_channels, stride, kernel_size)
    return check_equivalent(src_layer, tgt_layer)

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model