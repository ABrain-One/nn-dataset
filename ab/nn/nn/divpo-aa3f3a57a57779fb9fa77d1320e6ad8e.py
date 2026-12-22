import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1, expand_ratio=1, act_layer=nn.ReLU, drop_block=None):
        super().__init__()
        self.drop_block = drop_block
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.act_layer = act_layer
        self.expand_ratio = expand_ratio
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups

        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                ConvNormActivation(
                    in_channels, hidden_dim, kernel_size=1, norm_layer=nn.BatchNorm2d, activation_layer=act_layer
                )
            )
        layers.extend(
            [
                ConvNormActivation(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=kernel_size,
                    stride=self.stride,
                    padding=self.padding,
                    groups=hidden_dim,
                    norm_layer=nn.BatchNorm2d,
                    activation_layer=act_layer,
                ),
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.conv = nn.Sequential(*layers)

        self.add_identity = False
        if self.drop_block is not None and self.in_channels != self.out_channels:
            self.add_identity = True
            self.identity_conv = ConvNormActivation(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=self.stride,
                padding=0,
                norm_layer=nn.BatchNorm2d,
                activation_layer=act_layer,
            )

    def forward(self, x):
        if self.drop_block is not None:
            x = self.drop_block(x)
        x_residual = x
        x = self.conv(x)
        if self.add_identity:
            x_residual = self.identity_conv(x_residual)
        if self.use_res_connect:
            x = x + x_residual
        return x

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, "
            f"expand_ratio={self.expand_ratio})"
        )

class ConvNormActivation(nn.Sequential):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=None,
                 groups=1,
                 norm_layer=nn.BatchNorm2d,
                 activation_layer=nn.ReLU,
                 dilation=1,
                 inplace=True):
        if padding is None:
            padding = kernel_size // 2
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                dilation=dilation,
                groups=groups,
                bias=False),
            norm_layer(out_channels),
        ]
        if activation_layer is not None:
            layers.append(activation_layer(inplace=inplace))
        super().__init__(*layers)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.drop_path_rate = prm.get('drop_path_rate', 0.)
        self.drop_block_rate = prm.get('drop_block_rate', 0.)
        self.attn_drop_rate = prm.get('attn_drop_rate', 0.)
        self.drop_rate = prm.get('drop_rate', 0.)
        self.use_attn = prm.get('attn', False)
        self.use_se = prm.get('se', False)
        self.use_drop_block = prm.get('drop_block', False)
        self.use_drop_path = prm.get('drop_path', False)
        self.drop_path = None
        self.drop_block = None

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.layers = nn.Sequential(
            Block(32, 32, kernel_size=3, stride=1, padding=1, groups=32, expand_ratio=3, act_layer=nn.ReLU, drop_block=self.drop_block),
            Block(32, 32, kernel_size=3, stride=1, padding=1, groups=32, expand_ratio=3, act_layer=nn.ReLU, drop_block=self.drop_block),
            Block(32, 32, kernel_size=3, stride=1, padding=1, groups=32, expand_ratio=3, act_layer=nn.ReLU, drop_block=self.drop_block),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, self.num_classes)

        self.dropout = nn.Dropout(self.drop_rate)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.global_pool(x)
        x = x.flatten(1)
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