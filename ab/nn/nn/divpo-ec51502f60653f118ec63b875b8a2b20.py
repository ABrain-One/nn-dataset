import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.expand_ratio = expand_ratio
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ])
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.layers(x)
        else:
            return self.layers(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_shape = in_shape
        self.num_classes = num_classes = int(out_shape[0])
        self.num_blocks = [1, 2, 2, 2, 2]
        self.block_channels = [64, 128, 256, 512, 1024]
        self.feature_size = self.in_shape[-1] // 2 ** 4
        self._make_stem_and_body()
        self._make_classifier(num_classes)

    def _make_stem_and_body(self):
        in_channels = self.in_shape[1]
        layers = [
            nn.Conv2d(in_channels, self.block_channels[0], kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(self.block_channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        ]
        for i in range(1, len(self.num_blocks)):
            layers += [
                Block(
                    in_channels=self.block_channels[i - 1],
                    out_channels=self.block_channels[i],
                    stride=2,
                    expand_ratio=1
                )
            ]
            for _ in range(self.num_blocks[i] - 1):
                layers += [
                    Block(
                        in_channels=self.block_channels[i],
                        out_channels=self.block_channels[i],
                        stride=1,
                        expand_ratio=1
                    )
                ]
        self.stem_and_body = nn.Sequential(*layers)

    def _make_classifier(self, num_classes):
        self.classifier = nn.Linear(self.block_channels[-1], num_classes)

    def forward(self, x):
        x = self.stem_and_body(x)
        x = nn.functional.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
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