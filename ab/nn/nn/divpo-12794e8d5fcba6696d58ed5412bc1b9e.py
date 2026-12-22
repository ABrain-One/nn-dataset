import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.stride = stride
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, stride=1, expand_ratio=3),
            Block(32, 32, stride=1, expand_ratio=3),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        )
        self.layer1 = nn.Sequential(
            Block(32, 64, stride=1, expand_ratio=3),
            Block(64, 64, stride=1, expand_ratio=3),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        )
        self.layer2 = nn.Sequential(
            Block(64, 128, stride=1, expand_ratio=3),
            Block(128, 128, stride=1, expand_ratio=3),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        )
        self.layer3 = nn.Sequential(
            Block(128, 256, stride=1, expand_ratio=3),
            Block(256, 256, stride=1, expand_ratio=3),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = None

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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

    def get_complexity(self):
        return self.get_flops()

    def get_flops(self):
        input_size = (1, 32, 32)
        input_tensor = torch.randn(*input_size)
        flops = torch.profile(self, inputs=(input_tensor,), verbose=False).total_ops
        return flops

    def get_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_param_percentile(self, percentile):
        params = self.get_params()
        target_params = int(percentile * params / 100)
        return max(target_params, 1)

    def get_pruned_model(self, percentile):
        num_params = self.get_param_percentile(percentile)
        pruned_model = self.copy_structure()
        total_params = 0
        for child_name, child_module in self.named_children():
            if total_params < num_params:
                pruned_model.add_module(child_name, child_module)
                total_params += sum(p.numel() for p in child_module.parameters() if p.requires_grad)
            else:
                break
        return pruned_model

    def copy_structure(self):
        model_copy = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={}, device=self.device)
        for child_name, child_module in self.named_children():
            model_copy.add_module(child_name, child_module)
        return model_copy

    def prune_by_percentile(self, percentile):
        pruned_model = self.get_pruned_model(percentile)
        self.__class__ = type(self.__class__.__name__, (Net,), {'__module__': self.__module__})
        self.in_shape = pruned_model.in_shape
        self.out_shape = pruned_model.out_shape
        self.prm = pruned_model.prm
        self.device = pruned_model.device
        self.stem = pruned_model.stem
        self.layer1 = pruned_model.layer1
        self.layer2 = pruned_model.layer2
        self.layer3 = pruned_model.layer3
        self.avgpool = pruned_model.avgpool
        self.classifier = pruned_model.classifier
        self.criteria = pruned_model.criteria
        self.optimizer = pruned_model.optimizer