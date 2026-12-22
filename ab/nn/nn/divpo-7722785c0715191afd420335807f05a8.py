import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(64, 64, 2, bias=False)
        self.layer2 = self._make_layer(64, 128, 2, stride=2, bias=False)
        self.layer3 = self._make_layer(128, 256, 2, stride=2, bias=False)
        self.layer4 = self._make_layer(256, 512, 2, stride=2, bias=False)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, inplanes, planes, blocks, stride=1, bias=True):
        layers = []
        layers.append(nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=bias))
        layers.append(nn.BatchNorm2d(planes))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(blocks - 1):
            layers.append(nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=bias))
            layers.append(nn.BatchNorm2d(planes))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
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

    def _build_hook(self, prm):
        if prm.get('hook', False):
            hook_type = prm.get('hook_type', 'forward')
            hook_layer = prm.get('hook_layer', 'conv1')
            hook_f = prm.get('hook_f', lambda x: print(x.shape))
            assert hook_type in {'forward', 'backward'}, f'Invalid hook type {hook_type}'
            assert hook_layer in self.state_dict(), f'Invalid layer name {hook_layer}'
            if hook_type == 'forward':
                self._hook = self._register_forward_hook(hook_layer, hook_f)
            else:
                self._hook = self._register_backward_hook(hook_layer, hook_f)

    def _register_forward_hook(self, layer_name, hook_f):
        hook = lambda module, input, output: hook_f(output)
        layer = self._get_layer_by_name(layer_name)
        layer.register_forward_hook(hook)
        return hook

    def _register_backward_hook(self, layer_name, hook_f):
        hook = lambda module, grad_input, grad_output: hook_f(grad_output)
        layer = self._get_layer_by_name(layer_name)
        layer.register_backward_hook(hook)
        return hook

    def _get_layer_by_name(self, layer_name):
        for layer in self.children():
            if layer.__class__.__name__.lower() == layer_name.lower():
                return layer
            if isinstance(layer, nn.ModuleDict) or isinstance(layer, nn.ModuleList):
                for child_layer in layer.children():
                    child_layer_name = child_layer.__class__.__name__.lower() + '.' + layer_name.lower()
                    if child_layer_name in self.state_dict():
                        return child_layer
        raise ValueError(f'No layer named {layer_name}')

    def remove_hook(self):
        if hasattr(self, '_hook'):
            self._hook.remove()
            del self._hook