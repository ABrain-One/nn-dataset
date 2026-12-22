import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = self._make_block(64, 64, 2, stride=1)
        self.block2 = self._make_block(64, 128, 2, stride=2)
        self.block3 = self._make_block(128, 256, 2, stride=2)
        self.block4 = self._make_block(256, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def _make_block(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm, device):
    model.to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
    )
    model.criteria = (nn.CrossEntropyLoss().to(device),)
    return model, optimizer

def learn(model, train_data, device, prm):
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
        optimizer.step()

    return model

def create_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    class_name = 'Net'
    model_fn = eval(class_name)
    model = model_fn(in_shape, out_shape, prm, device)
    model.learn = lambda train_data: learn(model, train_data, device, prm)
    model.train_setup = lambda prm: train_setup(model, prm, device)
    model.parameters = model.state_dict
    model.to = lambda *args, **kwargs: model
    model._slow_parameters = lambda: [{'name': k, 'value': v.cpu().numpy()} for k, v in model.state_dict().items()]
    model.get_extra_config_length = lambda: 0
    model.export = lambda dst: None
    return model

def check_trace(model, x):
    model_copy = model.to(x.device)
    model_copy.eval()
    model_copy.requires_grad_(False)
    try:
        torch.jit.trace(model_copy, x)
        return True
    except:
        return False

def prune_model(model, max_params):
    model_size = count_parameters(model)
    while model_size > max_params:
        if isinstance(model, torch.nn.Module):
            for child_name, child_module in model.named_children():
                if count_parameters(child_module) > max_params:
                    if isinstance(child_module, torch.nn.Module):
                        child_pruned = prune_model(child_module, max_params)
                        if child_pruned is not None:
                            model.add_module(child_name, child_pruned)
                            break
                elif child_module is not model:
                    model.remove(child_module)
                    del child_module
                    break
            else:
                break
        else:
            break
    return model

def prune_conv_layers(model, max_params):
    pruned_layers = []
    for child_name, child_module in model.named_children():
        if isinstance(child_module, (torch.nn.Conv2d, torch.nn.Linear)):
            layer_params = count_parameters(child_module)
            if layer_params > max_params:
                child_pruned = prune_model(child_module, max_params)
                pruned_layers.append((child_name, child_pruned))
            else:
                pruned_layers.append((child_name, child_module))
        else:
            child_pruned = prune_conv_layers(child_module, max_params)
            pruned_layers.append((child_name, child_pruned))
    return prune_model(model, max_params)

def get_optimal_model_size(model, max_params):
    best_size = count_parameters(model)
    best_config = None

    def optimize_config(config, max_params, current_size):
        nonlocal best_size, best_config
        if count_parameters(model) <= max_params and count_parameters(model) < best_size:
            best_size = count_parameters(model)
            best_config = config

        for key in config:
            if key.endswith('_groups') or key.endswith('_channels'):
                for value in config[key]:
                    new_config = config.copy()