import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adapt to input shape
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(self.in_channels, 32, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(256 * 6 * 6, self.num_classes)
        self.to(device)
        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = None
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def __repr__(self):
        return f'Net (params: {self._get_n_params()}, shape: {self._get_layer_shapes(self.features)})'
    
    def _get_n_params(self):
        total_params = 0
        for layer in self.features:
            if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
                total_params += layer.weight.numel()
                if layer.bias is not None:
                    total_params += layer.bias.numel()
        total_params += self.classifier.weight.numel()
        if self.classifier.bias is not None:
            total_params += self.classifier.bias.numel()
        return total_params
    
    def _get_layer_shapes(self, layer):
        for module in layer:
            if isinstance(module, nn.Sequential):
                for sub_module in module:
                    if isinstance(sub_module, nn.Conv2d):
                        return sub_module.in_channels, sub_module.out_channels
            elif isinstance(module, nn.Conv2d):
                return module.in_channels, module.out_channels