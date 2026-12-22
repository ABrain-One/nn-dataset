import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device
    return net.to(device)

def get_input_channels(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def design_model(in_shape, out_shape, prm):
    in_channels = get_input_channels(in_shape)
    target_params = 500000
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Net = Net(in_shape, out_shape, prm, device)

    try:
        train_setup(Net, prm)
        input_dummy = torch.zeros((1, in_channels, 32, 32), device=device)
        torch.jit.script(Net(input_dummy)).save("temp_jit_module.pth")
        actual_params = count_params(Net)
    finally:
        if os.path.exists("temp_jit_module.pth"):
            os.remove("temp_jit_module.pth")

    pruned_layers = []
    for name, module in Net.named_modules():
        if isinstance(module, (nn.ReLU, nn.BatchNorm2d)) and module not in pruned_layers:
            if count_params(Net) <= target_params:
                break
            pruned_layers.append(module)
            if isinstance(module, nn.ReLU):
                module.inplace = False
            else:
                module.momentum = 0.9999

    for name, module in Net.named_modules():
        if any(isinstance(m, t) for t in pruned_layers) and isinstance(module, nn.Sequential):
            for sub_module in module:
                if sub_module not in pruned_layers:
                    Net._modules[name] = sub_module
                    break

    return Net