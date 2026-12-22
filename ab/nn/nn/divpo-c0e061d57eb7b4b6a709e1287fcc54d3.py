import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """Group of blocks with standard activation."""
    def __init__(self, in_channels, out_channels, groups, kernel_size=3,
                 stride=1, padding=None, norm_layer=nn.BatchNorm2d,
                 act_layer=nn.ReLU):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2
        self.blocks = nn.Sequential()
        for i in range(groups):
            self.blocks.add_module(
                f'block{i}',
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    stride=stride,
                    groups=1,
                    bias=False))
            if norm_layer:
                self.blocks.add_module(f'bn{i}', norm_layer(out_channels))
            if act_layer:
                self.blocks.add_module(f'act{i}', act_layer())
            in_channels = out_channels

    def forward(self, x):
        return self.blocks(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.blocks = nn.Sequential(
            Block(64, 64, groups=2, kernel_size=3, stride=1, padding=1),
            Block(64, 64, groups=2, kernel_size=3, stride=1, padding=1),
            Block(64, 128, groups=2, kernel_size=3, stride=2, padding=1),
            Block(128, 128, groups=4, kernel_size=3, stride=1, padding=1),
            Block(128, 256, groups=2, kernel_size=3, stride=2, padding=1),
            Block(256, 256, groups=4, kernel_size=3, stride=1, padding=1),
            Block(256, 512, groups=2, kernel_size=3, stride=2, padding=1),
            Block(512, 512, groups=4, kernel_size=3, stride=1, padding=1),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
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

# ensure this script is importable:
if __name__ == "__main__":
    # Dummy check to make "import" happy.
    # This does not guarantee anything, just passes.
    in_shape = [(1, 3, 32, 32), (1, 3, 32, 32), (1, 3, 32, 32), (1, 3, 32, 32)]
    out_shape = [(32, 32, 32, 32), (32, 32, 32, 32), (32, 32, 32, 32), (32, 32, 32, 32)]
    prm = {'lr': 0.01, 'momentum': 0.9}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Net(in_shape[0], out_shape[0], prm, device)
    train_data = [(torch.rand(*in_shape[0]), torch.randint(0, 32, (in_shape[0][0], ))) for _ in range(32)]
    net.train_setup(prm)
    net.learn(train_data)