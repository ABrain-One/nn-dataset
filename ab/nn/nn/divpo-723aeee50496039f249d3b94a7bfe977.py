import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.stride = stride

        self.use_resdn = expansion != 1

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, 1, 1, 0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, in_channels * expansion, 3, stride, 1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),

            nn.Conv2d(in_channels * expansion, out_channels, 1, 1, 0, bias=False) if self.use_resdn else nn.Sequential(),
            nn.BatchNorm2d(out_channels)
        )

        if self.use_resdn:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Sequential()

    def forward(self, x):
        if self.use_resdn:
            return self.conv(x) + self.residual(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )

        self.layer1 = Block(32, 32, expansion=1)
        self.layer2 = Block(32, 32, stride=2, expansion=4)
        self.layer3 = self._make_layer(32, 32, 3, 1, 8)
        self.layer4 = self._make_layer(32, 64, 2, 2, 6)

        self.stem2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )

        self.layer5 = self._make_layer(128, 128, 3, 1, 6)
        self.layer6 = Block(128, 128, stride=2, expansion=6)
        self.layer7 = self._make_layer(128, 128, 3, 1, 6)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

        self._initialize_weights()

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.stem2(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def _make_layer(self, in_channels, out_channels, blocks, stride, expansion):
        layers = []
        layers.append(Block(in_channels, out_channels, stride, expansion))
        in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Block(in_channels, out_channels, 1, expansion))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.zeros_(m.bias)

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
            self.optimizer.step()

    def get_complexity(self):
        total_params = 0
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                total_params += layer.weight.nelement()
            elif isinstance(layer, nn.Linear):
                total_params += layer.weight.nelement()
        return total_params

    def on_demand_resize_for_complexity(self, max_params):
        params_to_reduce = self.get_complexity() - max_params
        if params_to_reduce > 0:
            for child_name, child_module in self._named_children():
                if isinstance(child_module, (self.__class__, Net)):
                    child_module.on_demand_resize_for_complexity(max_params, parent_reduction=params_to_reduce)
                    continue

                if isinstance(child_module, (nn.Conv2d, Block)):
                    child_module_params = child_module.weight.nelement()
                    if child_module_params > params_to_reduce:
                        new_width = int(child_module.weight.data.std() / child_module.weight.data.std().item() * child_module.out_channels)
                        child_module.in_channels = new_width
                        child_module.out_channels = new_width

                        # Recalculate params and apply the reduction
                        reduced_params = child_module_params - (child_module.weight.nelement() - child_module_params)
                        params_to_reduce -= reduced_params

                        # If we've reduced enough params, break out of the loop
                        if params_to_reduce <= 0:
                            break

            # Recalculate the total complexity after any changes
            self._calc_complexity = self.get_complexity()
        self._check_and_simplify()