import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels * expansion, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels * expansion)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            Block(32, 64, stride=1),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, stride=1),
            Block(128, 128),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(128, 256, stride=1),
            Block(256, 256),
            Block(256, 256)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        in_channels = 256 * 6 * 6
        num_classes = int(out_shape[0])
        self.classifier = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __add__(self, other):
        return sum(self.parameters()) + sum(other.parameters())
    def __radd__(self, other):
        return sum(self.parameters()) + sum(other.parameters())

def check_shape(shape):
    return shape

def estimate_complexity(m):
    flops = 0
    for layer in m.children():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            flops += layer.in_channels * layer.out_channels * layer.kernel_size[0] * layer.kernel_size[1]
            flops += layer.out_channels
        elif isinstance(layer, nn.MaxPool2d):
            flops += layer.kernel_size[0] * layer.kernel_size[1] - 1
        elif isinstance(layer, (nn.ReLU, nn.BatchNorm2d)):
            flops += layer.num_features
    return flops

class SearchSpace():
    def __init__(self, max_params):
        self.max_params = max_params
        self.choices = {
            'Block': [
                {'kernel_size': [3], 'padding': [1], 'stride': [1], 'expansion': [1]},
                {'kernel_size': [3], 'padding': [1], 'stride': [2], 'expansion': [1]},
            ],
        }

    def propose_architecture(self):
        model_candidate = Net(
            in_shape=(3, 32, 32),
            out_shape=(100,),
            prm={},
            device=torch.device('cpu')
        )
        complexity = estimate_complexity(model_candidate)
        
        while complexity > self.max_params:
            for mod_name in list(model_candidate._modules):
                mod = model_candidate._modules[mod_name]
                if not isinstance(mod, Block): continue
                
                delattr(model_candidate, mod_name)
                choices = self.choices[mod.__class__.__name__]
                chosen_params = {}
                for attr_name in mod.__dict__:
                    if not attr_name.islower(): continue
                    attr_values = [getattr(mod, attr_name)]
                    if attr_name == 'kernel_size' and isinstance(getattr(mod, attr_name), int):
                        attr_values = [3]
                    chosen_params[attr_name] = choices[0][attr_name]
                    setattr(mod, attr_name, chosen_params[attr_name])
                
                model_candidate._modules[mod_name] = mod
                
                model_candidate.apply(self.prune_conv_bn)
                complexity = estimate_complexity(model_candidate)
                if complexity <= self.max_params: break
        
        return model_candidate
    
    def prune_conv_bn(self, m):
        if isinstance(m, nn.Conv2d) and m.out_channels == 3:
            m.kernel_size = 3
            m.padding = 1
        if isinstance(m, nn.BatchNorm2d) and m.num_features == 3:
            m.num_features = 1