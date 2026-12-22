import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride=stride, padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

        if in_channels == out_channels:
            self.residual = nn.Sequential()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        if self.in_channels == self.out_channels:
            return self.relu(self.conv(x) + self.residual(x))
        else:
            return self.relu(self.conv(x))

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
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, expansion=6),
            Block(32, 64, stride=2),
            Block(64, 64, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        self.layer1 = Block(64, 128, stride=2, expansion=6)
        self.layer2 = SelfAttentionBlock(128, 128, expansion=6)
        self.layer3 = nn.Sequential(
            Block(128, 256, stride=2, expansion=6),
            Block(256, 256, expansion=6)
        )
        self.layer4 = nn.Sequential(
            Block(256, 512, stride=2, expansion=6),
            Block(512, 512, expansion=6)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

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
        x = self.avgpool(x)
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
            self.optimizer.step()

class SelfAttentionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(out_channels, (out_channels // 4) * 1 * 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        residual = self.conv(x)
        attention = self.attention(residual)
        attention = attention.expand_as(residual)
        return residual * attention

# Calculate the total number of parameters
def calculate_total_params(model):
    total_params = 0
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
            total_params += layer.weight.nelement()
    return total_params

# Assign the target number of parameters and prune if necessary
def set_num_params(model, target_params):
    total_params = calculate_total_params(model)
    if total_params > target_params:
        pruning_ratio = (total_params - target_params) / total_params
        for layer in model.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                weight = layer.weight
                num_elements_to_zero = int(weight.nelement() * pruning_ratio)
                value_to_zero = weight.mean().item()
                if weight.ndim == 4:
                    # For 2D convolutional layers
                    indices_to_zero = torch.topk(weight.flatten(), k=num_elements_to_zero)[1]
                    weight.flatten()[indices_to_zero] = value_to_zero
                else:
                    # For fully connected layers
                    indices_to_zero = torch.topk(weight, k=num_elements_to_zero)[1]
                    weight[indices_to_zero] = value_to_zero
        total_params = calculate_total_params(model)
        if total_params > target_params:
            set_num_params(model, target_params)  # Retry pruning if still over the target
    return total_params

# Dummy input for estimating the forward pass time
dummy_input = torch.randn(1, 3, 32, 32)

# Estimate