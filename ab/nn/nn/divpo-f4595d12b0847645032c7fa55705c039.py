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
        self.features = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.2),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(1024, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()


def check_accuracy(loader, model, device="cuda"):
    model.eval()
    num_correct = 0
    num_samples = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum()
            num_samples += predictions.size(0)
    model.train()
    return num_correct.float() / num_samples


def train_epoch(model, train_loader, val_loader, optimizer, criterion, device):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

def get_model_complexity_info(model, input_size, as_strings=True, print_per_layer_stat=True, verbose=True):
    hooks = []

    def hook_fn(module, input, output):
        in_size = input[0].size()
        num_params = sum(p.numel() for p in module.parameters())
        kernel_size = module.kernel_size
        in_channels = in_size[1]
        conv_out_channels = output.size()[1]
        kernel_volume = (in_channels * kernel_size[0] * kernel_size[1]) if len(kernel_size) > 1 else (in_channels * kernel_size[0])
        params = num_params + conv_out_channels * kernel_volume
        act_size = output.size()
        act_volume = act_size[1] * act_size[2] * act_size[3]
        flops = params * act_volume
        hooks.append((in_channels, kernel_volume, conv_out_channels, params, flops))

    model.apply(lambda module: module.register_forward_hook(hook_fn) if hasattr(module, 'weight') else None)
    input = torch.rand(input_size).to(next(model.parameters()).device)
    _ = model(input)

    total_params = 0
    total_conv_out_channels = 0
    total_kernel_volume = 0
    total_flops = 0
    total_act_volume = 0
    for hook in hooks:
        total_params += hook[3]
        total_kernel_volume += hook[1]
        total_conv_out_channels += hook[2]
        total_flops += hook[4]

    total_act_volume = total_conv_out_channels * input_size[2] * input_size[3]
    total_params_per_image = total_params / input_size[0]
    total_kernel_volume_per_image = total_kernel_volume / input_size[0]
    total_conv_out_channels_per_image = total_conv_out_channels / input_size[0]
    total_flops_per_image = total_flops / input_size[0]
    total_act_volume_per_image = total_act_volume / input_size[0]

    if as_strings:
        param_str = '{:.1f} M'.format(total_params_per_image / 1e6)
        kernel_volume_str = '{:.1f} M'.format(total_kernel_volume_per_image / 1e6)
        conv_out_channels_str = '{:.1f}'.format(total_conv_out_channels_per_image)
        flops_str = '{:.1f} G'.format(total_flops_per_image / 1e9)
        act_volume_str = '{:.1f} M'.format(total_act_volume_per_image / 1e6)
    else:
        param_str = total_params_per_image
        kernel_volume_str = total_kernel_volume_per_image
        conv_out_channels_str = total_conv_out_channels_per_image
        flops_str = total_flops_per_image
        act_volume_str = total_act_volume_per_image

    if verbose:
        print('Total params: ', param_str)