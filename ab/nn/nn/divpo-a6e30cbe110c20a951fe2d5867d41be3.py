import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.expand_ratio = expand_ratio
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        hidden_dim = in_channels * expand_ratio
        
        self.use_res_connect = self.stride == 1 and in_channels == out_channels
        
        # Pointwise convolution
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        
        # Depthwise convolution
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        
        # Pointwise convolution to match dimensions
        self.conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        identity = x
        
        # First convolution
        out = self.conv1(x)
        out = self.bn1(out)
        out = nn.functional.relu6(out, inplace=True)
        
        # Second convolution
        out = self.conv2(out)
        out = self.bn2(out)
        out = nn.functional.relu6(out, inplace=True)
        
        # Third convolution
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.use_res_connect:
            out += identity
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.act = nn.ReLU(inplace=True)
        
        self.layers = nn.Sequential(
            Block(32, 16, stride=1, expand_ratio=1),  # No stride here since we already halved the spatial dimensions
            Block(16, 24, stride=2, expand_ratio=4),
            Block(24, 24, stride=1, expand_ratio=4),
            Block(24, 40, stride=2, expand_ratio=4),
            Block(40, 40, stride=1, expand_ratio=4),
            Block(40, 80, stride=2, expand_ratio=4),
            Block(80, 80, stride=1, expand_ratio=4),
            Block(80, 80, stride=1, expand_ratio=4),
            Block(80, 320, stride=1, expand_ratio=4),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(320, self.num_classes, kernel_size=1)
        )
        
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.layers(x)
        x = x.squeeze(3).squeeze(2)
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