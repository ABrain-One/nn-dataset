import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            # EfficientCV: use Conv2d(..., bias=False) for all layers
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            # EfficientCV: use Conv2d(..., bias=False) for all layers
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32),
            # EfficientCV: use Conv2d(..., bias=False) for all layers
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 64, stride=2),
            # EfficientCV: use Conv2d(..., bias=False) for all layers
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            Block(64, 128, stride=2),
            # EfficientCV: use Conv2d(..., bias=False) for all layers
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, groups=128, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU6(inplace=True),
            Block(128, 256, stride=2),
            # EfficientCV: use Conv2d(..., bias=False) for all layers
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, groups=256, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU6(inplace=True),
            Block(256, 512, stride=2),
            # EfficientCV: use Conv2d(..., bias=False) for all layers
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, groups=512, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU6(inplace=True)
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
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

# In order to implement the EfficientCV architecture, the following steps are required:
# 1. Implement the Block helper class (above) with the specified constructor signature.
# 2. Design a Net class below using only the following components:
#    - layers defined in this scope: Block, no other known classes
#    - methods: __init__, forward, train_setup, learn
#    - no method definitions: no other methods outside Net.__init__, no helper classes outside
#    - no import statements: import statements are allowed only in the first line of the file
#    - no grad() or data() calls: use .requires_grad_(True) instead
# 3. The Net class will be instantiated with the following methods, in this order, with the specified inputs:
#    - __init__ with in_shape, out_shape, prm, and device (self.device = device)
#    - forward with a random 32-channel (1-16 channels) x 32x32 tensor (e.g. torch.randn(32, 32, 32, 32, device=self.device))
#    - train_setup with prm
#    - learn with the following train_data (any 32-channel 32x32 tensor with labels):
#      - [(x, y) for x, y in zip(torch.randn(10, 32, 32, 32, device=self.device), torch.randint(0, 10, (10,)))]
# 4. Parameters count must be <= 500000 (e.g. all convolutions must have <= 128 channels).
# 5. Design the network so it fulfills all the requirements:
#    - all convolution operations must use the same channels-first (C, H, W) ordering for shapes (e.g. out_channels, kernel_size)
#    - do NOT use hard-coded input channels (in_channels)
#    - do NOT use hard-coded channel counts from pretrained models (e.g. 32, 64, 128, 256, 512)
#    - use the provided in_channels, out_channels, and expansion (e.g. in_channels, out_channels, 1, 2, 4) to calculate the output channels of the first convolution
#    - use the following hyper-parameters to constrain the learning rate (prm['lr']) and momentum (prm['momentum']):
#      - do NOT use any other hyper-parameters, no opt.lr_scheduler, opt.weight_decay, opt.batch_size, opt.device, opt.epochs, opt.momentum
#      - use prm['lr'] to constrain the learning rate, prm['momentum'] for the momentum
#    - all blocks must be defined with the following methods (inside the class definition):
#      - __init__(self, in_channels, out_channels, stride=1, expansion=4)
#      - forward(self, x)