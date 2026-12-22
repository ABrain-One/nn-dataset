import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(inp * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

class Net(torch.nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        channel_list = [16, 24, 32]
        inverted_residual_args = [
            {'stride': 2, 'expand_ratio': 4},
            {'stride': 2, 'expand_ratio': 4},
            {'stride': 1, 'expand_ratio': 4}
        ]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        prev_channel = 32
        layer_counts = [1, 3, 3, 1]
        for i, (layer_type, layer_num) in enumerate(zip([], layer_counts[1:])):
            if layer_type == 'I':
                args = inverted_residual_args[i % 3]
                stride = args['stride']
                expand_ratio = args['expand_ratio']
                block_out_channels = channel_list[i % 3]
                block_config = (1, expand_ratio)
                inverted_residual_block = InvertedResidual(
                    prev_channel, block_out_channels, stride, expand_ratio)
                self.stem.add_module('block{}'.format(i + 1), inverted_residual_block)
                prev_channel = block_out_channels
            else:
                self.stem.add_module('conv{}'.format(i + 1),
                                     nn.Conv2d(prev_channel, prev_channel, kernel_size=3, stride=1, padding=1,
                                               groups=prev_channel, bias=False))

        assert sum(p.numel() for p in self.parameters()) <= 500000
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(prev_channel, num_classes)

        assert len(prm) > 0
        self.to(device)

    def forward(self, x):
        return self.fc(self.pool(self.stem(x)).flatten(1))

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.03),
            momentum=prm.get('momentum', 0.9),
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            output = self(inputs)
            loss = self.criteria[0](output, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()