import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                )
            )
        layers.extend([
            nn.Sequential(
                nn.Conv2d(hidden_dim if expand_ratio != 1 else in_channels,
                          hidden_dim, 3, stride, 1,
                          groups=hidden_dim if expand_ratio != 1 else 1,
                          bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_channels),
            ),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            InvertedResidual(32, 32, 1, 2.0),
            InvertedResidual(32, 64, 2, 2.0),
            InvertedResidual(64, 64, 1, 2.0)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, out_shape[0])

        self.dropout_rate = prm.get('dropout', 0.2)

        self.apply_dropout = (prm.get('dropout', 0.0) > 0)

        self.dropout = None
        if self.apply_dropout:
            self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))

        self.momentum = prm.get('momentum', 0.9)

        self._last_layer_channels = 64

        self.num_head_layers = 1

        if self.dropout is not None:
            self.dropout = self.dropout

        self.bn_head = nn.BatchNorm1d(
            self._last_layer_channels, momentum=self.momentum)

        self.head = nn.Linear(
            self._last_layer_channels, out_shape[0], bias=False)

    def _block(self, channels_in, channels_out, stride):
        return InvertedResidual(
            channels_in, channels_out, stride, 2.0)

    def _blocks_until_res_block_count(self, count):
        block_counts = [0, 0, 0, 0, 1, 1, 1, 2, 3, 4, 6, 8, 11, 16, 22, 30]
        # assert 1 <= count <= 16
        return block_counts[count - 1]

    def _make_stem(self, channels):
        return self.stem

    def _head_layers(self, layers, out_channels):
        self.last_layer_channels = out_channels
        self.num_head_layers = 0
        for layer in layers:
            self.num_head_layers += 1
            if isinstance(layer, nn.Linear):
                self._last_layer_channels = layer.in_features

    def forward(self, x):
        x = self.stem(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        if self.dropout:
            x = self.dropout(x)
        x = self.bn_head(x)
        x = self.head(x)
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