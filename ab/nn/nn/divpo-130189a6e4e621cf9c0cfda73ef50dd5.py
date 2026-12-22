import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        self.use_res_connect = stride == 1 and in_channels == out_channels

        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, bias=False, groups=hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.use_res_connect:
            out = out + residual
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, expansion=6)
        self.layer2 = self._make_layer(32, 32, 3, 1, 6)
        self.layer3 = Block(32, 64, 2, expansion=6)
        self.layer4 = self._make_layer(64, 64, 3, 1, 6)
        self.layer5 = Block(64, 128, 2, expansion=6)
        self.layer6 = self._make_layer(128, 128, 3, 1, 6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
                nn.init.kaiming_uniform_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

        self._last_stride = 2

      

    def _make_layer(self, in_channels, out_channels, blocks, stride, expansion):
        layers = []
        layers.append(Block(in_channels, out_channels, stride, expansion))
        in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Block(in_channels, out_channels, 1, expansion))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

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

    def _get_complexity(self, module, input_size):
        # This function is used to estimate the complexity of the model
        # It's used to ensure that the model stays under the parameter limit
        if isinstance(module, nn.Conv2d):
            # Calculate the complexity based on the number of operations
            # for a Conv2d layer (this is a simplification, the actual
            # complexity formula would be more complex)
            kernel_ops = module.in_channels * module.out_channels
            kernel_ops *= (module.kernel_size[0] * module.kernel_size[1]
                           + 1)  # +1 for bias
            total_conv_ops = kernel_ops * module.stride[0] * module.stride[1]

            # Account for the shortcut connections
            if isinstance(module, Block) and module.use_res_connect:
                total_conv_ops *= 2

            # Estimate memory consumption based on input_size and layer parameters
            # (this is a simplification, the actual formula would be more complex)
            output_dims = (input_size[0], module.out_channels,
                           int(input_size[2] / module.stride[0]),
                           int(input_size[3] / module.stride[1]))
            output_size = torch.tensor(output_dims).prod().item()
            total_mem_ops = total_conv_ops * output_size

            return total_conv_ops + total_mem_ops

        if isinstance(module, (nn.BatchNorm2d, nn.Linear)):
            # BatchNorm2d and Linear layers have a fixed complexity
            # based on their output features
            if isinstance(module, nn.Linear):
                # Linear layers contribute to memory ops only
                output_dims = (input_size[0], module.out_features)
                output_size = torch.tensor(output_dims).prod().item()
                return output_size

            return module.out_channels

        if isinstance(module, nn.Sequential):
            # Recursively sum the complexity of all child modules
            return sum(self._get_complexity(m, input_size) for m in module)

        return 0

    def get_complexity(self, input_size):
        # Estimate the total complexity of the model
        # This function is used to ensure that the model stays under the
        # parameter limit by pruning unused layers and reducing the model size.
        total_complexity = sum(
            self._get_complexity(module, input_size)
            for module in self.modules()
            if isinstance(module, nn.Conv2d)
        )
        return total_complexity