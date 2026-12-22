import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# NOTE: this is the only place where you should import any classes
# Make sure to remove any top-level imports in the other two files

class Block(nn.Module):
    """
    Attention:
    - Must contain the following arguments in __init__: dim, depth, groups, mlp_ratio, drop_path
    - Must support a 'depth_start' argument (used in the final layer, to support different depth levels)
    - Must implement forward(self, x)

    You can add additional methods or private classes to support more complex patterns.
    """
    # If you need, you can also add a __post_init__(self) method
    def __init__(self, dim, depth, groups, mlp_ratio, drop_path, depth_start=1):
        super().__init__()
        # TODO: implement a transformer block

    def forward(self, x):
        # TODO: implement a transformer block
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.drop_prob = prm.get('dropout', 0.)
        self.block_depth = 2
        self.channels_list = [64, 128, 256, 512]
        self.groups = [4, 8, 16, 32]
        self.mlp_ratio = 2.

        self.stem = nn.Sequential(
            nn.Conv2d(self.channels, self.channels_list[0], 3, 1, 1),
            nn.BatchNorm2d(self.channels_list[0]),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            Block(dim=self.channels_list[0], depth=self.block_depth, groups=self.groups[0], mlp_ratio=self.mlp_ratio, drop_path=0.1, depth_start=1),

            nn.Conv2d(self.channels_list[0], self.channels_list[1], 3, 1, 1),
            nn.BatchNorm2d(self.channels_list[1]),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            Block(dim=self.channels_list[1], depth=self.block_depth, groups=self.groups[1], mlp_ratio=self.mlp_ratio, drop_path=0.1, depth_start=2),

            nn.Conv2d(self.channels_list[1], self.channels_list[2], 3, 1, 1),
            nn.BatchNorm2d(self.channels_list[2]),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            Block(dim=self.channels_list[2], depth=self.block_depth, groups=self.groups[2], mlp_ratio=self.mlp_ratio, drop_path=0.1, depth_start=3),

            nn.Conv2d(self.channels_list[2], self.channels_list[3], 3, 1, 1),
            nn.BatchNorm2d(self.channels_list[3]),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self.head = nn.Linear(self.channels_list[3], self.num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.head(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for batch, label in train_data:
            batch = batch.to(self.device)
            label = label.to(self.device)
            self.optimizer.zero_grad()
            output = self(batch)
            loss = self.criteria(output, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.)
            self.optimizer.step()