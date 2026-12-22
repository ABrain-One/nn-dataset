import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.bn = nn.BatchNorm2d(in_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]
        self.num_classes = int(out_shape[0])
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, self.num_classes)

    def build_features(self):
        layers = []
        layers.append(nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1))
        layers.append(Block(64))
        layers.append(nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        layers.append(Block(64))
        layers.append(nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        layers.append(Block(64))
        layers.append(nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        layers.append(Block(64))
        return nn.Sequential(*layers)

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def supported_pruning_techniques():
        return {'channel_pruning', 'structured_pruning'}

    def supported_quantization_schemes():
        return {'weight_only', 'activation_only', 'symmetric', 'asymmetric'}

    def supported_deployment_targets():
        return {'edge', 'cloud'}

    def supported_deployment_schemes():
        return {'optimized_for_latency', 'optimized_for_size', 'balanced'}

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

    def prune(self, pruning_technique, pruning_ratio):
        if pruning_technique == 'channel_pruning':
            pruning_ratio = pruning_ratio
        elif pruning_technique == 'structured_pruning':
            pruning_ratio = pruning_ratio
        else:
            raise ValueError(f'Unsupported pruning technique: {pruning_technique}')

        for module in self.features.modules():
            if isinstance(module, nn.Conv2d):
                if pruning_technique == 'channel_pruning':
                    prune.l1_norm(module, pruning_ratio)
                elif pruning_technique == 'structured_pruning':
                    prune.random_structured(module, pruning_ratio)

    def quantize(self, quantization_scheme):
        if quantization_scheme == 'weight_only':
            quantization_scheme = torch.quantization.QConfig(
                activation=torch.quantization.default_fake_quant,
                weight=torch.quantization.default_weight_quant_scheme
            )
        elif quantization_scheme == 'activation_only':
            quantization_scheme = torch.quantization.QConfig(
                activation=torch.quantization.default_fake_quant,
                weight=torch.quantization.default_weight_quant_scheme
            )
        elif quantization_scheme == 'symmetric':
            quantization_scheme = torch.quantization.QConfig(
                activation=torch.quantization.default_fake_quant,
                weight=torch.quantization.default_weight_quant_scheme
            )
        elif quantization_scheme == 'asymmetric':
            quantization__scheme = torch.quantization.QConfig(
                activation=torch.quantization.default_fake_quant,
                weight=torch.quantization.default_weight_quant_scheme
            )
        else:
            raise ValueError(f'Unsupported quantization scheme: {quantization_scheme}')

        torch.quantization.prepare(self, inplace=True, qconfig=quantization_scheme)

    def deploy(self, deployment_target, deployment_scheme):
        if deployment_target == 'edge':
            if deployment_scheme == 'optimized_for_latency':
                self.fuse_modules()
                self.optimize_for_latency()
            elif deployment_scheme == 'optimized_for_size':
                self.fuse_modules()
                self.optimize_for_size()
            elif deployment_scheme == 'balanced':
                self.fuse_modules()
                self.optimize_for_latency()
                self.optimize_for_size()
        elif deployment_target == 'cloud':
            if deployment_scheme == 'optimized_for_latency':
                self.optimize_for_latency()
            elif deployment_scheme == 'optimized_for_size':
                self.optimize_for_size()
            elif deployment_scheme == 'balanced':
                self.optimize_for_latency()
                self.optimize_for_size()
        else:
            raise ValueError(f'Unsupported deployment target: {deployment_target}')