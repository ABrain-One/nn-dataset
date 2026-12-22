import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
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
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expand_ratio=4),
            Block(32, 32, expand_ratio=4),
            Block(32, 32, expand_ratio=4),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 64, expand_ratio=4),
            Block(64, 64, expand_ratio=4),
            Block(64, 64, expand_ratio=4),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(64, 128, expand_ratio=4),
            Block(128, 128, expand_ratio=4),
            Block(128, 128, expand_ratio=4)
        )
        self.classifier = nn.Linear(128, num_classes)

        self.dropout = prm.get('dropout', 0.2)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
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

# Utility class for layer creation
class LayerCreator:
    @staticmethod
    def create_layer(layer_config, out_channels):
        if isinstance(layer_config, dict):
            layer_type = list(layer_config.keys())[0]
            layer_params = list(layer_config.values())[0]

            if layer_type == 'Conv2d':
                return nn.Conv2d(out_channels, **layer_params)
            elif layer_type == 'BatchNorm2d':
                return nn.BatchNorm2d(out_channels, **layer_params)
            elif layer_type == 'Linear':
                return nn.Linear(out_channels, **layer_params)
            elif layer_type == 'MaxPool2d':
                return nn.MaxPool2d(**layer_params)

            raise NotImplementedError(f'Layer {layer_type} is not supported')
        elif isinstance(layer_config, list):
            layers = []
            for i in range(len(layer_config) - 1):
                layers.append(LayerCreator.create_layer(layer_config[i], out_channels))
                out_channels = layer_config[i+1]['Linear']['out_features']
            layers.append(LayerCreator.create_layer(layer_config[-1], out_channels))
            return nn.Sequential(*layers)
        else:
            raise NotImplementedError(f'Layer {layer_type} is not supported')

class ChannelAttentiveBlock(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channels, num_channels // 2, 1)
        self.conv2 = nn.Conv2d(num_channels // 2, num_channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = torch.mean(x, dim=(2, 3), keepdim=True)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sigmoid(y)
        x = x * y
        return x


class EdgeAwareAttentiveBlock(nn.Module):
    def __init__(self, num_channels, kernel_size):
        super().__init__()
        self.num_channels = num_channels
        self.kernel_size = kernel_size

        self.conv1 = nn.Conv2d(num_channels, num_channels // 2, kernel_size=1)
        self.conv2 = nn.Conv2d(num_channels // 2, num_channels, kernel_size=1)
        self.conv3 = nn.Conv2d(num_channels, num_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = torch.mean(x, dim=1, keepdim=True)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.conv3(y)
        y = self.sigmoid(y)
        x = x * y
        return x


class DepthwiseSeparableConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, padding=1, dilation=1):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=padding,
                                        dilation=dilation, groups=in_channels, bias=False)
        self.pointwise_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise_conv(x)
        x = self.pointwise_conv(x)
        x = self.batch_norm(x)
        x = self.relu(x)
        return x


class MixedGroupedBlock(nn.Module):
    def __init__(self, num_groups, num_channels, num_out_channels, out_channels, block_type):
        super().__init