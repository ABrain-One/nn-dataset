import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_bn),
            nn.ReLU(inplace=True)
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, stride=1)
        self.layer2 = Block(32, 64, stride=2, use_bn=False)
        self.layer3 = nn.Sequential(
            Block(64, 64),
            Block(64, 64)
        )
        self.layer4 = Block(64, 128, stride=2)
        self.layer5 = nn.Sequential(
            Block(128, 128),
            Block(128, 128),
            Block(128, 128)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return "EdgeFriendlyNet"

def check_shapes(in_shape, layer_specs):
    batch_size = in_shape[0]
    channels = in_shape[1]
    height = in_shape[2]
    width = in_shape[3]
    
    for layer in layer_specs:
        assert 'in_channels' in layer, f"No in_channels specified for layer {layer}"
        assert 'out_channels' in layer, f"No out_channels specified for layer {layer}"
        assert 'kernel_size' in layer, f"No kernel_size specified for layer {layer}"
        
        in_channels = layer['in_channels']
        out_channels = layer['out_channels']
        kernel_size = layer['kernel_size']
        stride = layer.get('stride', 1)
        padding = layer.get('padding', 'same')
        
        if padding == 'same':
            # Calculate padding to keep spatial dimensions same
            effective_kernel_size = kernel_size + (kernel_size - 1)
            padding = (effective_kernel_size - 1) // 2
        
        # Calculate output height and width
        height = (height + 2 * padding - kernel_size) // stride + 1
        width = (width + 2 * padding - kernel_size) // stride + 1
        
        # Update channels for next layer
        channels = out_channels
    
    return {
        'out_shape': [channels, height, width],
        'in_channels': channels
    }

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Define layer specifications
    layer_specs = [
        {'in_channels': in_shape[1], 'out_channels': 32, 'kernel_size': 3},
        {'in_channels': 32, 'out_channels': 32, 'kernel_size': 3},
        {'in_channels': 32, 'out_channels': 64, 'kernel_size': 3, 'stride': 2},
        {'in_channels': 64, 'out_channels': 64, 'kernel_size': 3},
        {'in_channels': 64, 'out_channels': 64, 'kernel_size': 3},
        {'in_channels': 64, 'out_channels': 128, 'kernel_size': 3, 'stride': 2},
        {'in_channels': 128, 'out_channels': 128, 'kernel_size': 3},
        {'in_channels': 128, 'out_channels': 128, 'kernel_size': 3},
        {'in_channels': 128, 'out_channels': 128, 'kernel_size': 3},
        {'in_channels': 128, 'out_channels': 128, 'kernel_size': 3, 'stride': 2}
    ]
    
    # Calculate output shape after all layers
    shapes = check_shapes(in_shape, layer_specs)
    out_channels = shapes['out_channels']
    
    # Create model instance
    model = Net(in_shape, out_shape, prm, device)
    model.layer1 = Block(32, 32)
    model.layer2 = Block(32, 64, stride=2, use_bn=False)
    model.layer3 = nn.Sequential(Block(64, 64), Block(64, 64))
    model.layer4 = Block(64, 128, stride=2)
    model.layer5 = nn.Sequential(Block(128, 128), Block(128, 128), Block(128, 128))
    
    # Check if the number of output channels matches the expected number of classes
    assert out_channels == out_shape[0], "Output channels mismatch with the number of classes"
    
    return model