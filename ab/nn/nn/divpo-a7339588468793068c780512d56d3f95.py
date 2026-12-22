import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-128
            # e.g. nn.Sequential(
            #     # 32 -> 128
            #     nn.Conv2d(32, 128, kernel_size=3, stride=2, padding=1, bias=False),
            #     nn.BatchNorm2d(128),
            #     nn.ReLU(inplace=True),
            #     # 128 -> 128
            #     nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            #     nn.BatchNorm2d(128),
            #     nn.ReLU(inplace=True),
            #     # 128 -> 32
            #     nn.Conv2d(128, 32, kernel_size=3, stride=2, padding=1, bias=False),
            #     nn.BatchNorm2d(32),
            #     nn.ReLU(inplace=True)
            # )
            # ... repeat blocks as needed ...
            # Final pool and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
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

# Edge-friendly max parameter count: 500000
# Design goal: achieve it or come as close as possible while keeping latency low.
# Example below is a starting point. Optimize it for params, latency, and beauty.
# Each layer's:
#    - width (out_channels)
#    - height (kernel_size)
#    - num_bottleneck_blocks (e.g. 3 for "d=1, n=3")
#    - use skip_connection (e.g. True for d=1, n=3)
#    - stick to integer values
#    - try various widths (32-128) and heights (2-3)
#    - chain several of these blocks to reach/exceed 500000 params
# Remember to keep latency low:
#    - use depth-wise separable convolutions (3x1 instead of 1x3)
#    - use stride>=2 for big pools (e.g. 2 instead of 1)
#    - use squeeze-excite blocks (https://arxiv.org/abs/1709.01507)

# Generated response