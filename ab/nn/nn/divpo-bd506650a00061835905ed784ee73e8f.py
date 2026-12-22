import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, act_layer=nn.ReLU6, drop_prob=0.):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            # expand
            layers.append(nn.Conv2d(in_channels, hidden_dim, 1, bias=False))
            layers.append(act_layer())
        layers.extend([
            # depthwise conv
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            act_layer(),
            # project
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)
        self.drop = nn.Dropout(drop_prob)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.drop(self.conv(x))
        else:
            return self.drop(self.conv(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            Block(32, 32, expand_ratio=3, act_layer=nn.ReLU6, drop_prob=0.1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.1)
        )
        self.classifier = nn.Linear(32, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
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