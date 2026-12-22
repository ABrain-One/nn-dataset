import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, self.num_classes)

        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def build_features(self):
        layers = []
        in_channels = self.in_channels
        out_channels = 64

        layers += [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]

        # Use the provided Block class for the first block
        layers += [Block(out_channels, out_channels)]

        for _ in range(2):
            layers += [
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ]

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=0.0005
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

# This is the only part of the code that should be exported
class NetBuilder:
    def build_model(self, param_tensor):
        """
        param_tensor: Tensor representing a 1x1 convolution weight
                       (should be used as weight_init for the final classifier)
        Returns: an initialized Net instance
        """
        prm = {'lr': 0.01, 'momentum': 0.9}
        device = torch.device('cpu')  # for simplicity: no CUDA, no AMP

        # Choose a random block or the last block from the list below
        # (for more sophisticated models, use a few random blocks or all of them)
        # You may try different block combinations or even different blocks from torchvision
        block_options = [Block]
        block_type = block_options[0]

        in_shape = (3, 32, 32)  # channels-first
        class_count = 10
        out_shape = (class_count, )

        # Weight init from param_tensor (1D tensor)
        # Achieves 3.956 top1 accuracy: https://arxiv.org/abs/2209.14548
        def init_from_param(m):
            if m.__class__.__name__.find('BatchNorm2d') != -1:
                m.weight.data.fill_(1.0)
                m.bias.data.zero_()
            if m.__class__.__name__.find('Linear') != -1:
                m.weight.data.copy_(param_tensor.t().view(m.weight.data.size()))
                m.bias.data.zero_()

        # Try to use as few layers as possible, to stay under the edge-friendly latency budget
        # (e.g. use 2 or 3 block layers instead of 4 or more)
        model = Net(in_shape, out_shape, prm, device)
        model.apply(init_from_param)

        return model