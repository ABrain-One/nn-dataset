import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    net.device = device
    return net

def get_input_shape(dataset):
    return (3, 32, 32)  # channels-first (C, H, W) format expected by the model

def design_model(in_shape, out_shape, prm):
    in_channels = in_shape[1]  # should be 3 for CIFAR-10
    target_params = 500000

    # Since we are using channels-first (C, H, W) format, we need to adjust the input channels accordingly
    in_channels = in_shape[0]  # should be 3 for CIFAR-10

    # Fallback design in case the above logic fails (should not be triggered for CIFAR-10)
    in_channels = 3

    model = Net(in_shape, out_shape, prm, device='cpu')
    current_params = count_params(model)

    while current_params > target_params:
        for name, child in model.named_children():
            if hasattr(child, 'apply_pruning'):
                child.apply_pruning(prm)
                break
            if isinstance(child, (nn.Sequential, nn.ModuleList)):
                for idx, child_module in enumerate(child):
                    if hasattr(child_module, 'apply_pruning'):
                        child_module.apply_pruning(prm)
                        break
        current_params = count_params(model)

    for layer_idx, layer in enumerate(model.stem):
        if isinstance(layer, nn.Conv2d):
            layer_params = layer.in_channels * layer.out_channels * layer.kernel_size[0] * layer.kernel_size[1]
            if layer_params < current_params - target_params:
                layer.out_channels = int((target_params - current_params) / layer_idx + 1)
                current_params = count_params(model)

    return train_setup(model, prm), current_params