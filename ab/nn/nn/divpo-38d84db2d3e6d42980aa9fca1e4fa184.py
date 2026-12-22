import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, has_residual, has_projection, norm_layer, activation):
        super().__init__()
        self.has_residual = has_residual
        self.has_projection = has_projection
        
        # Convolutional group
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = norm_layer(out_channels)
        self.act1 = activation()
        
        # Convolutional group
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = norm_layer(out_channels)
        
        # Projection mapping
        if self.has_projection:
            self.proj = nn.Conv2d(in_channels, out_channels, stride)
        else:
            self.proj = nn.Identity()

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.has_residual:
            if self.has_projection:
                identity = self.proj(x)
            out += identity

        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        n = 3
        k = 96

        self.conv_stem = nn.Conv2d(in_channels, k, kernel_size=7, stride=2, padding=3)
        self.norm_stem = nn.BatchNorm2d(k)
        self.act_stem = nn.ReLU(inplace=True)
        self.pool_stem = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        num_blocks_per_group = (n - 1) // 2

        num_channels = [(k, False)] + [(2 * k, True)] * num_blocks_per_group
        
        blocks = []
        for i, (out_channels, has_projection) in enumerate(num_channels):
            stride = 2 if i + 1 < num_blocks_per_group else 1
            blocks.append(
                Block(
                    in_channels=k,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    has_residual=i > 0,
                    has_projection=has_projection,
                    norm_layer=nn.BatchNorm2d,
                    activation=nn.ReLU
                )
            )
            k = out_channels

        self.blocks = nn.Sequential(*blocks)
        self.norm_end = nn.BatchNorm2d(k)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.num_params = sum(p.numel() for p in self.parameters())
        self.classifier = nn.Linear(k, num_classes)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.norm_stem(x)
        x = self.act_stem(x)
        x = self.pool_stem(x)

        x = self.blocks(x)
        x = self.norm_end(x)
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