import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class SimpleBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_planes, planes, stride=1):
        super(SimpleBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(planes, planes * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes * self.expansion)

        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion)
            )
            
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += self.shortcut(x) if hasattr(self, 'shortcut') else x
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple[int], out_shape: tuple[int], prm: dict, device: str) -> None:
        super().__init__()
        self.device = device
        
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        base_width = 16
        depth = [2, 2, 2]
        self.depth = sum(depth)
        
        # Compute total number of parameters in convolutional layers
        n = sum(depth)
        block_avg = sum((w + 2*(w // 8)) * ((2 * w // 8) + 1) * (base_width + 2 * (base_width // 8)) for w in depth) / n
        conv_params = base_width * in_channels * block_avg
        
        # Ensure the total parameter count does not exceed the limit
        while (conv_params + num_classes * (base_width + 2 * (base_width // 8))) > 500000:
            base_width -= 1
            block_avg = sum((w + 2*(w // 8)) * ((2 * w // 8) + 1) * (base_width + 2 * (base_width // 8)) for w in depth) / n
            conv_params = base_width * in_channels * block_avg
        
        self.in_planes = base_width

        self.conv1 = nn.Conv2d(in_channels, self.in_planes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        layers = []
        for r in range(len(depth)):
            stride = 2 if r == 0 else 1
            layers += [SimpleBlock(self.in_planes, base_width, stride)]
            self.in_planes = base_width * SimpleBlock.expansion
            for _ in range(1, depth[r]):
                layers += [SimpleBlock(base_width * SimpleBlock.expansion, base_width)]

        self.layer1 = nn.Sequential(*layers)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(base_width * SimpleBlock.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _no_grad_wt_copy(self, src, name):
        if not isinstance(src, nn.Parameter):
            raise TypeError("Can't copy non-parameter module {}".format(name))
        storage = src._values().detach().clone().cpu().numpy()
        new_param = nn.Parameter(torch.from_numpy(storage)).to(self.device)
        setattr(self, name, new_param)

    def named_apply(self, fn, prefix='', local_dict=None):
        result = OrderedDict()
        for name, p in self._parameters.items():
            if name in local_dict:
                result[prefix + name] = move_to_device(local_dict[name], self.device)
            elif getattr(p, 'requires_grad', False):
                result[prefix + name] = move_to_device(p, self.device)
        for name, module in self._modules.items():
            submodule_prefix = prefix + name + '.'
            result.update(module.named_apply(fn, submodule_prefix, local_dict))
        return result

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)

        return x

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=prm.get('lr', 0.01), 
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, data_loader: torch.utils.data.DataLoader) -> float:
        self.train()
        running_loss = 0.0
        for images, labels in data_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item()
        return running_loss / len(data_loader)