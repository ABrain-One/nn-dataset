import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def conv_bn(inp, oup, stride):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU(inplace=True)
    )

def conv_1x1_bn(inp, oup):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU(inplace=True)
    )

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(round(inp * expand_ratio))
        self.conv = nn.Sequential(
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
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
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, self.num_classes)

        self._init_weights()

    def build_features(self):
        layers = []
        layers.append(conv_bn(self.in_channels, 32, 2))
        layers.append(InvertedResidual(32, 32, 1, 1))
        layers.append(InvertedResidual(32, 32, 2, 1))
        layers.append(InvertedResidual(32, 32, 1, 1))
        self.features = nn.Sequential(*layers)
        return self.features

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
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

    def supported_hyperparameters(self):
        return ['lr', 'momentum']

    def get_regularization_loss(self, prm):
        return 0.

    def get_loss(self):
        return nn.CrossEntropyLoss()

    def get_accuracy(self, data_loader):
        return 0.

    def get_optimizer(self, prm):
        return torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

    def get_regularization_strength(self, prm):
        return prm.get('weight_decay', 0.0)

    def get_momentum(self, prm):
        return prm.get('momentum', 0.9)

    def get_dropout(self, prm):
        return prm.get('dropout', 0.5)

    def get_pruning_rate(self, prm):
        return prm.get('pruning_rate', 0.0)

    def get_pruning_threshold(self, prm):
        return prm.get('pruning_threshold', 0.0)

    def get_pruning_criterion(self, prm):
        return prm.get('pruning_criterion', 'weight')

    def get_pruning_amount(self, prm):
        return prm.get('pruning_amount', 0.0)

    def get_pruning_mode(self, prm):
        return prm.get('pruning_mode', 'uniform')

    def get_pruning_global_unstructured(self, prm):
        return prm.get('pruning_global_unstructured', False)

    def get_pruning_dim(self, prm):
        return prm.get('pruning_dim', -1)

    def get_pruning_sparsity(self, prm):
        return prm.get('pruning_sparsity', 0.0)

    def get_pruning_structured_params(self, prm):
        return prm.get('pruning_structured_params', None)

    def get_adaptive_input_size(self, prm):
        return prm.get('adaptive_input_size', False)

    def get_adaptive_input_size_divisor(self, prm):
        return prm.get('adaptive_input_size_divisor', 32)

    def get_adaptive_input_size_min(self, prm):
        return prm.get('adaptive_input_size_min', 256)

    def get_adaptive_input_size_max(self, prm):
        return prm.get('adaptive_input_size_max', 256)

    def get_adaptive_input_aspect_ratio(self, prm):
        return prm.get('adaptive_input_aspect_ratio', True)

    def get_adaptive_input_aspect_ratio_range(self, prm):
        return prm.get('adaptive_input_aspect_ratio_range', 0.33)

    def get_adaptive_input_aspect_ratio_bins(self, prm):
        return prm.get('adaptive_input_aspect_ratio_bins', 5)

    def get_adaptive_input_aspect_ratio_fixed(self, prm):
        return prm.get('adaptive_input_aspect_ratio_fixed', False)

    def get_adaptive_input_aspect_ratio_value(self, prm):
        return prm.get('adaptive_input_aspect_ratio_value', 1.0)

    def get_adaptive_input_aspect_ratio_offset(self, prm):
        return prm.get('adaptive_input_aspect_ratio_offset', 0.0)

    def get_adaptive_input_aspect_ratio_clip(self, prm):
        return pr