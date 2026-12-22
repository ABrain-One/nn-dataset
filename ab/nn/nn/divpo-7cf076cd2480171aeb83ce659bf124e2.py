import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # should be 3 for CIFAR-10
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_output_shape(self):
        batch_size = 1
        dummy_input = torch.randn(in_shape, device=self.device)
        with torch.no_grad():
            output = self(dummy_input)
        return output.shape

    def get_by_name(self, module_name):
        return getattr(self, module_name)

    def get_all_names(self):
        return list(self.state_dict().keys())

    def to_device(self, device):
        self.to(device)

    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def set_lr(self, lr):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_momentum(self):
        return self.optimizer.param_groups[0]['momentum']

    def set_momentum(self, momentum):
        for param_group in self.optimizer.param_groups:
            param_group['momentum'] = momentum

    def get_dropout(self):
        return self.classifier[0].p

    def set_dropout(self, dropout):
        self.classifier[0] = nn.Dropout(p=dropout)
        self.to_device(self.device)

    def get_input_resolution(self):
        return tuple(self.avgpool.output_size)

    def get_weight_decay(self):
        return self.get_weight_decay_from_optimizer()

    def set_weight_decay(self, weight_decay):
        for param_group in self.optimizer.param_groups:
            param_group['weight_decay'] = weight_decay

    def get_weight_decay_from_optimizer(self):
        return self.optimizer.param_groups[0].get('weight_decay', 0.0)

    def set_bn_momentum(self, momentum):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = momentum

    def get_bn_momentum(self):
        bn_module = next(iter(self.modules()), None)
        if bn_module and isinstance(bn_module, nn.BatchNorm2d):
            return bn_module.momentum
        return None

    def set_bn_eps(self, eps):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps = eps

    def get_bn_eps(self):
        bn_module = next(iter(self.modules()), None)
        if bn_module and isinstance(bn_module, nn.BatchNorm2d):
            return bn_module.eps
        return None

    def get_kernel_sizes(self):
        return [m.kernel_size for m in self.modules() if isinstance(m, nn.Conv2d)]

    def get_input_channel_counts(self):
        return [m.in_channels for m in self.modules() if isinstance(m, nn.Conv2d)]

    def get_output_channel_counts(self):
        return [m.out_channels for m in self.modules() if isinstance(m, nn.Conv2d)]

    def get_hyperparameters(self):
        return {
            'lr': self.get_lr(),
            'momentum': self.get_momentum(),
            'dropout': self.get_dropout(),
            'weight_decay': self.get_weight_decay()
        }

    def set_hyperparameters(self, prm):
        self.set_lr(prm.get('lr', self.get_lr()))
        self.set_momentum(prm.get('momentum', self.get_momentum()))
        self.set_dropout(prm.get('dropout', self.get_dropout()))
        self.set_weight_decay(prm.get('weight_decay', self.get_weight_decay()))

    def get_all_hyperparameters(self):
        return {
            'lr': self.get_lr(),
            'momentum': self.get_momentum(),
            'dropout': self.get_dropout(),
            'weight_decay': self.get_weight_decay()
        }

    def get_max_batch_size(self):
        return 32

    def get_input_resolution(self):
        return (32, 32)

    def get_input_size(self):
        return (32, 32, 3)

    def get_output_size(self):
        return self.get_output_shape()[1:]

    def get_mean_image(self, dataset_mean=(0.49139968, 0.48215827, 0.44653091)):
        return torch.tensor(dataset_mean).view(1, 3, 1, 1).to(self.device)

    def get_std_image(self, dataset_std=(0.24703233, 0.24348505, 0.26158784)):
        return torch.tensor(dataset_std).view(1, 3, 1, 1).to(self.device)

    def forward_with_stats(self, x, return_stats=False):
        stats = {'input_min': x.min(), 'input_max': x.max(), 'input_mean': x.mean(), 'input_std': x.std()}
        x = self.conv1(x)
        stats['conv1_min'] = x.min()
        stats['conv1_max'] = x.max()
        stats['conv1_mean'] = x.mean()
        stats['conv1_std'] = x.std()
        x = self