import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True)
        )
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True)
        )
        self.project_conv = nn.Sequential(
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            # No ReLU here to preserve dimensions for skip connection
        )

    def forward(self, x):
        out = self.expand_conv(x)
        out = self.depthwise_conv(out)
        out = self.project_conv(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = Block(32, 32, expansion=1)
        self.layer2 = SelfAttentionBlock(32, 32, expansion=1)
        self.layer3 = nn.Sequential(
            Block(32, 64, stride=2, expansion=6),
            SelfAttentionBlock(64, 64, expansion=6),
            Block(64, 64, expansion=6),
            SelfAttentionBlock(64, 64, expansion=6),
            Block(64, 128, stride=2, expansion=6)
        )
        self.layer4 = nn.Sequential(
            Block(128, 128, expansion=6),
            SelfAttentionBlock(128, 128, expansion=6),
            Block(128, 128, expansion=6),
            SelfAttentionBlock(128, 128, expansion=6),
            Block(128, 256, stride=2, expansion=6)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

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
            self.optimizer.step()

class SelfAttentionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, expansion=6):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels // expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels // expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 4, kernel_size=1, stride=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        attention = self.attention(x)
        channel_attention = self.channel_attention(attention)
        spatial_attention = self.spatial_attention(channel_attention)
        out = x * spatial_attention
        return out

# Calculate the total number of parameters
def get_total_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

def ensure_under_or_equal_params(module, max_params):
    total_params = get_total_params(module)
    if total_params > max_params:
        raise ValueError(f"The model is too large. The total number of parameters ({total_params}) is over the limit ({max_params}).")
    return total_params

# Example of how to use ensure_under_or_equal_params to keep under the parameter limit
def __repr__(self):
    """Return a detailed string representation of the module."""
    # This is an example of how you might use the helper to ensure the model stays within the parameter limit
    module_str = super().__repr__()
    max_params = 500000  # Example limit, replace with the actual limit for this model
    total_params = ensure_under_or_equal_params(self, max_params)
    return f"{module_str} (actual params: {total_params} <= limit {max_params})"

# Now, let's define the Net class with the given constraints and using the SelfAttentionBlock we defined above