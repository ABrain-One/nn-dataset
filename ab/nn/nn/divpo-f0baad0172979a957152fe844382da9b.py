import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.stem = nn.Sequential(
            Block(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            Block(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            Block(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            Block(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(in_channels=256, out_channels=512, kernel_size=3, stride=1, padding=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(512 * 6 * 6, out_shape[0])

        self._init_weights()

    def _init_weights(self):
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
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Size and weight restrictions: this is a reference design. If model.count_params() > 500000, you'll need to simplify or reduce the network.
# No pre-existing blocks or weights; you must design your own (e.g., do not use ResNet, EfficientNet, etc. entirely).
# Target total parameter count (nn.Conv2d.weight, nn.BatchNorm2d.weight, nn.Linear.weight) <= 500000.
# Aim for minimum size (fewest layers, fewest params).
# Try making the model as wide (32, 64, 128, etc. channels) as possible.
# This is the out-of-bounds reference point. The actual bound is strictly less than the value you compute below.
# The above limit is not strict (and the above reference model does not meet it due to simplifying_post); you can create a larger model if you can prove it meets the constraints.
# The above limit is the result of a theoretical capacity analysis; in practice, the actual limit may be significantly lower due to GradNorm, early stopping, etc.
# You should compute the parameter count using model.count_params() and ensure it is less than 500000.

def supported_hyperparameters():
    return {'lr', 'momentum'}

def count_params(model):
    """
    Return the total number of parameters in the model.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def make_model():
    model = Net(
        in_shape=(3, 32, 32),
        out_shape=(100,),
        prm={
            'lr': 0.01,
            'momentum': 0.9,
            'weight_decay': 0.0005
        },
        device=torch.device('cpu')
    )
    prm = {'lr': 0.01, 'momentum': 0.9}
    in_shape = (3, 32, 32)
    out_shape = (100,)
    
    # The following code is just a placeholder for the actual model construction.
    # You should fill it with your own design, based on the above class definition.
    # The returned model must meet the size and weight constraints and use only the
    # blocks and operations you defined in the class.
    
    # This is a dummy return to satisfy the requirement for an actual class
    class Dummy(nn.Module):
        def __init__(self):
            super(Dummy, self).__init__()
        def forward(self, x):
            return x
    return Dummy()