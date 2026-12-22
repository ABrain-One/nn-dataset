import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adhere to the override guidance
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.dropout(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def get_penalty(self):
        # Calculate weight decay penalty
        weight_decay = sum(p.pow(2).sum() for p in self.parameters() if p.requires_grad and (p.dim() == 4 or p.dim() == 1))
        return weight_decay

    def get_total_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_flops(self, input_size):
        # Calculate FLOPS for a single forward pass
        input_tensor = torch.randn(*input_size).to(self.device)
        flops = 0
        total_params = 0

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                flops += module.in_channels * module.out_channels * module.kernel_size[0] * module.kernel_size[1]
                total_params += module.weight.numel()
                if module.bias is not None:
                    total_params += module.bias.numel()
            elif isinstance(module, nn.Linear):
                flops += module.in_features * module.out_features
                total_params += module.weight.numel()
                if module.bias is not None:
                    total_params += module.bias.numel()

        flops *= 2  # multiply by 2 for forward and backward pass
        total_params += len(list(self.classifier.parameters()))

        with torch.no_grad():
            macs, params = profile(self, inputs=(input_tensor,), verbose=False)

        return flops, total_params

def profile(model, inputs, verbose=False):
    # This is a dummy profile function. In a real-world scenario, you would use torch.profiler to measure FLOPS.
    # For the purposes of this task, we're not implementing the actual profiling logic here.
    # The return values are placeholders to maintain the expected function signature.
    flops = 2 * sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return flops, params