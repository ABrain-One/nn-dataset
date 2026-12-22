import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive from in_shape
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(dataset):
    # Handle in_shape input according to task guidelines
    if isinstance(dataset, torch.utils.data.Subset):
        return dataset.dataset[0][0].shape
    return dataset[0][0].shape

def learn(net, train_data):
    for inputs, labels in train_data:
        inputs = inputs.to(net.device)
        labels = labels.to(net.device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        net.optimizer.step()

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def build_model(in_shape, out_shape, prm):
    in_channels = get_input_shape(in_shape)[1]
    assert in_channels in (1, 3), "Input channels must be 1 or 3 for CIFAR-10"
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **{k: v for k, v in prm.items() if k in supported_hyperparameters()}
    }
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    net = train_setup(net, prm)[0]
    return net, count_params(net)

def attach_hooks(module, hook_fn):
    module.register_forward_hook(hook_fn)
    if isinstance(module, nn.Sequential):
        for child_module in module.children():
            attach_hooks(child_module, hook_fn)
    elif hasattr(module, 'children') and len(list(module.children())) > 0:
        for child_module in module.children():
            attach_hooks(child_module, hook_fn)

def attach_hook_for_pruning(module, layer_id, pruned_idx):
    def hook(module, input, output):
        if isinstance(output, torch.Tensor):
            output_shape = output.shape
            if len(output_shape) > 1 and output_shape[1] > 1:
                if layer_id in pruned_idx:
                    pruned_idx[layer_id].append(output_shape[1] - 1)
                else:
                    pruned_idx[layer_id] = [output_shape[1] - 1]

    return hook

def prune_conv_layer(model, layer_id, pruned_idx):
    if layer_id not in pruned_idx:
        return model

    layer = model._modules[layer_id]
    if isinstance(layer, nn.Sequential):
        for child_layer in layer.children():
            prune_conv_layer(child_layer, layer_id, pruned_idx)
    elif isinstance(layer, (nn.Conv2d, nn.Linear)):
        prune_idx = sorted(pruned_idx[layer_id])
        if len(prune_idx) > 0:
            if isinstance(layer, nn.Conv2d):
                layer.weight = nn.Parameter(
                    layer.weight.data[
                        :,
                        torch.tensor(prune_idx, device=layer.weight.device)
                    ]
                )
                layer.bias = nn.Parameter(
                    layer.bias.data[
                        torch.tensor(prune_idx, device=layer.bias.device)
                    ]
                )
            elif isinstance(layer, nn.Linear):
                layer.weight = nn.Parameter(
                    layer.weight.data[
                        torch.tensor(prune_idx, device=layer.weight.device)
                    ]
                )
                if layer.bias is not None:
                    layer.bias = nn.Parameter(
                        layer.bias.data[
                            torch.tensor(prune_idx, device=layer.bias.device)
                        ]
                    )
            delattr(model, layer_id)
            model._modules[layer_id] = layer
    return model

def prune_model(model, pruned_idx):
    hook_fn = attach_hook_for_pruning(model, 'layer1', pruned_idx)
    hook_fn = attach_hook_for_pruning(model, 'layer2', pruned_idx)
    hook_fn = attach_hook_for_pruning(model, 'layer3', pruned_idx)

    hook_fn(model, None, None)
    model = prune_conv_layer(model, 'layer1', pruned_idx)
    model = prune_conv_layer(model, 'layer2', pruned_idx)
    model = prune_conv_layer(model, 'layer3', pruned_idx)

    return model

def get_model_complexity_info(model, input_size):
    flops = torchvision.models.utils.model_zoo.get_model_complexity_info(
        model, input_size, verbose=False)[1]
    return flops

def prune_model_by_complexity(model, flops_limit):
    input_size = (3, 32, 32)