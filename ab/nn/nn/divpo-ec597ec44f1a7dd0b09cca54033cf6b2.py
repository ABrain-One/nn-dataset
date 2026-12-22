import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Implement the Net class below.
class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.dropout = prm.get('dropout', 0.0)
        self.blocks = nn.Sequential(
            Block(self.channels, 32, 3, 1, 1, self.dropout, 1, 1),
            Block(32, 32, 3, 1, 1, self.dropout, 1, 1),
            nn.MaxPool2d(2, 2),
            Block(32, 64, 3, 1, 1, self.dropout, 1, 1),
            Block(64, 64, 3, 1, 1, self.dropout, 1, 1),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 3, 1, 1, self.dropout, 1, 1),
            Block(128, 128, 3, 1, 1, self.dropout, 1, 1),
            nn.MaxPool2d(2, 2),
            Block(128, 256, 3, 1, 1, self.dropout, 1, 1)
        )
        self.classifier = nn.Linear(256, self.num_classes)

    def forward(self, x):
        x = self.blocks(x)
        x = x.mean(dim=(2,3))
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

class Block(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dropout,
            groups=1,
            expansion=1
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels * expansion, 1, 1, 0, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels * expansion),
            nn.ReLU6(inplace=True)
        )

    def forward(self, x):
        return self.block(x)
    # Verify with: python -m torch.utils.mobile_optimizer mobilenet_v2_torchscript_quantized.pt
    # Edge tpu compilation command: edgetpu_compiler -s -i 1 --out_dir=. out.tflite
    # Batch size and input shape are set to 1, and input shape is (3, 32, 32)