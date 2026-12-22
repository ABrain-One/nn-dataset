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
                # depthwise
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # pointwise
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                # pointwise
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # depthwise
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # pointwise
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class EfficientNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(EfficientNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # EfficientNet-like block here
            InvertedResidual(32, 16, 2, 1),
            InvertedResidual(16, 24, 2, 6),
            InvertedResidual(24, 40, 2, 6),
            InvertedResidual(40, 80, 2, 6),
            InvertedResidual(80, 112, 1, 6),
            InvertedResidual(112, 192, 2, 6),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(192, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.model = EfficientNet(in_channels, num_classes)
        self.learning_rate = prm.get('lr', 0.01)

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learning_rate)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.forward(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters_with_default(self):
        return {'lr', 'momentum', 'weight_decay'}

    def supported_hyperparameters_with_dropout(self):
        return {'lr', 'momentum', 'dropout'}

    def supported_hyperparameters_with_momentum(self):
        return {'lr', 'momentum'}

    def supported_hyperparameters_with_weight_decay(self):
        return {'lr', 'momentum', 'weight_decay'}

    def supported_hyperparameters_with_dropout_and_momentum(self):
        return {'lr', 'momentum', 'dropout'}

    def supported_hyperparameters_with_dropout_and_weight_decay(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_weight_decay(self):
        return {'lr', 'momentum', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout(self):
        return {'lr', 'momentum', 'dropout'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay_and_lr(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay_and_lr_and_weight_decay(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay_and_lr_and_momentum(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay_and_lr_and_momentum_and_weight_decay(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay_and_lr_and_momentum_and_dropout(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay_and_lr_and_momentum_and_dropout_and_weight_decay(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay_and_lr_and_momentum_and_dropout_and_weight_decay_and_lr(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay_and_lr_and_momentum_and_dropout_and_weight_decay_and_lr_and_momentum(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay_and_lr_and_momentum_and_dropout_and_weight_decay_and_lr_and_momentum_and_dropout(self):
        return {'lr', 'momentum', 'dropout', 'weight_decay'}

    def supported_hyperparameters_with_momentum_and_dropout_and_weight_decay_and_lr_and_momentum_and_dropout_and_weight_decay_and_lr_and_momentum_and_dropout_and_weight_decay(self):
        return