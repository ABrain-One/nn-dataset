import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                # pw
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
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
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 32, 2, 4),
            InvertedResidual(32, 64, 2, 4)
        )
        self.blocks = nn.Sequential(
            InvertedResidual(64, 64, 1, 1),
            InvertedResidual(64, 64, 2, 4),
            InvertedResidual(64, 96, 2, 4),
            InvertedResidual(96, 96, 1, 1),
            InvertedResidual(96, 96, 1, 1),
            InvertedResidual(96, 160, 2, 4),
            InvertedResidual(160, 160, 1, 1),
            InvertedResidual(160, 160, 1, 1)
        )
        self.classifier = nn.Linear(160, num_classes)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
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

# Ensure the following class is defined and exported:
class Block:
    def __init__(self, channels):
        self.depthwise = InvertedResidual(channels, channels, 1, 1)

    def forward(self, x):
        return self.depthwise(x)

# This is the entry point of the program.
# It must generate a single tensor (not a list) of size (B, C, H, W).
# This will be the input tensor for the model defined above.
# Use the in_shape (C, H, W) argument to define the input channels, size, and data type.
# The resulting tensor should be a 4-dimensional array of shape (B, C, H, W) with floating point values of type torch.float32.
# All channels must be present in the output tensor.
# The maximum number of channels across all output channels should not exceed 83.80 (for best results).
# The maximum number of channels across all output channels should not exceed 83.80.
# This is the only number you can use to define the number of output channels in the model.
# The resulting tensor must use a data type of torch.float32.
# The maximum number of elements in the resulting tensor (across all channels) should be <= 65536.
# The maximum number of elements in the resulting tensor (across all channels) should be <= 65536.
# The maximum number of elements in the resulting tensor (across all channels) should be <= 65536.
# You MUST generate a tensor with the same size (H, W) as the input (B, C, H, W).
# You MUST generate a tensor with the same size (H, W) as the input (B, C, H, W).
# You MUST generate a tensor with the same size (H, W) as the input (B, C, H, W).
# The maximum number of FLOPs you can use is 856912384 (the FLOPs budget is 856912384).
# The maximum number of FLOPs you can use is 856912384 (the FLOPs budget is 856912384).
# The maximum number of FLOPs you can use is 856912384 (the FLOPs budget is 856912384).
# You are NOT allowed to use any other variables or constants from outside this scope.
# You are NOT allowed to use any other variables or constants from outside this scope.
# You are NOT allowed to use any other variables or constants from outside this scope.
# You are NOT allowed to use any other variables or constants from outside this scope.
# You are NOT allowed to use any other variables or constants from outside this scope.
# You are NOT allowed to use any other variables or constants from outside this scope.
# You are NOT allowed to use any other variables or constants from outside this scope.
# You are NOT allowed to use any other variables or constants from outside this scope.
# You are NOT allowed to use any other variables or constants from outside this scope.
# You are NOT allowed to use any other variables or constants from outside this scope.
# You are NOT allowed to use any other variables or constants from outside this