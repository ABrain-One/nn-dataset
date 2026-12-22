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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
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
            weight_decay=prm.get('weight_decay', 0.0001)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def get_flops(self, dummy_input):
        flops, params = profile(self, inputs=(dummy_input,), verbose=False)
        return flops.item()

def profile(module, inputs, verbose=False):
    inputs = [inputs[0].to('cuda')]
    flops, params = get_model_complexity_info(module, inputs, as_strings=False, print_per_layer_stat=False)
    return torch.tensor(flops, device='cuda'), torch.tensor(params, device='cuda')

def get_model_complexity_info(model, input_res, as_strings=True, print_per_layer_stat=True):
    from torchvision.models.utils import model_debug
    hooks = []

    def hook_wrapper(hook, mod, inp, outp):
        # Compute flops
        if isinstance(inp, (list, tuple)):
            inp = inp[0]
        ops = torch.nn.functional.conv2d
        op_name = 'conv'
        if isinstance(mod, (torch.nn.MaxPool2d, torch.nn.AvgPool2d)):
            op_name = 'pool'
            kernel_size = mod.kernel_size
            stride = mod.stride
            if isinstance(mod, torch.nn.MaxPool2d):
                ops = torch.nn.functional.max_pool2d
            else:
                ops = torch.nn.functional.avg_pool2d
        else:
            if len(inp.shape) == 4:
                kernel_size = mod.kernel_size
                stride = mod.stride
                padding = mod.padding
                dilation = mod.dilation
                groups = mod.groups
                if isinstance(mod, torch.nn.BatchNorm2d):
                    if mod.affine:
                        ops = torch.nn.functional.batch_norm
                        op_name = 'bn'
                else:
                    ops = torch.nn.functional.conv2d
                    op_name = 'conv'
            else:
                ops = None
                op_name = 'linear'
        if ops is not None:
            if op_name == 'conv':
                flops_input = inp.shape[1] * inp.shape[2] * inp.shape[3]
                flops_weight = mod.weight.shape[0] * mod.weight.shape[1] * mod.weight.shape[2] * mod.weight.shape[3]
                flops = ops(inp, mod.weight, None, stride, padding, dilation, groups, flops_input).shape
                flops = flops[1] * flops[2] * flops[3] * flops_weight
                flops = flops.to('cpu').numpy().item()
            else:
                flops = ops(inp).shape
                flops = flops[1] * flops[2] * flops[3]
                flops = flops.to('cpu').numpy().item()
        else:
            flops = 0

        # Compute params
        if op_name == 'conv':
            params = mod.weight.shape[0] * mod.weight.shape[1] * mod.weight.shape[2] * mod.weight.shape[3]
            if mod.bias is not None:
                params += mod.bias.shape[0]
            if isinstance(mod, torch.nn.BatchNorm2d) and mod.affine:
                params += mod.weight.shape[0] * 2
        else:
            params = 0
        if print_per_layer_stat:
            print('%s: %.3f M %.3f K' % (op_name, flops / 1e6, params / 1e3))
        return flops, params

    for mod in model.children():
        hook = mod.register_forward_hook(hook_wrapper)
        hooks.append(hook)
    with torch.no_grad():
        model(*input_res)
    for hook in hooks:
        hook.remove()
    hooks.clear()
    if as_strings:
        return model_debug.format_statistics(model_debug.Statistics(flops=0, params=0))
    else:
        return 0, 0

def check_miss_rate(model, dataset, device):
    if isinstance(dataset, torch.utils.data.Subset):
        dataset = dataset.dataset
    if isinstance(dataset, torch.utils.data.DataLoader):
        dataset = list(dataset)[0][1]
    if isinstance(dataset, torch.Tensor):
        dataset