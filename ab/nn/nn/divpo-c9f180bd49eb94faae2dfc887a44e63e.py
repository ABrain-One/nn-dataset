import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            Block(in_channels, 32, stride=2),
            Block(32, 64, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.features = nn.Sequential(
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            Block(128, 256, stride=2),
            Block(256, 256),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __add_block(self, in_channels, out_channels, kernel_size, padding, stride):
        return Block(in_channels, out_channels, kernel_size, padding, stride)

    def _create_grid(self, grid_size):
        grid = torch.zeros(size=(2, grid_size, grid_size), dtype=torch.float32)
        grid[:, ::2, ::2] = torch.tensor([[1, 0], [0, 1]], dtype=torch.float32)
        grid[:, ::2, 1::2] = F.pad(grid[:, ::2, :grid_size - 1], (0, 1), mode='constant', value=0)
        grid[:, 1::2, ::2] = F.pad(grid[:, :grid_size - 1, ::2], (0, 1), mode='constant', value=0)
        grid[:, 1::2, 1::2] = torch.tensor([[1, 0], [0, 1]], dtype=torch.float32)
        return grid

    def _get_affine_grid(self, theta, size):
        theta = torch.stack([theta[:, :2, :2], theta[:, :2, -1:]], dim=3)
        theta = theta.view(-1, 2, 3)
        theta = theta.transpose(1, 2).contiguous()
        grid = F.affine_grid(theta, size, align_corners=False)
        return grid

    def _apply_affine_transform(self, feat_map, theta, grid_size, fill_value):
        feat_map_shape = feat_map.shape[-2:]
        theta = theta.to(feat_map.device)
        theta = theta.unsqueeze(dim=1)
        theta = theta.repeat(1, feat_map_shape[0], 1, 1)
        grid = self._get_affine_grid(theta, feat_map.size())
        feat_map = F.grid_sample(feat_map, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        if fill_value is not None:
            feat_map = feat_map.clamp(min=0, max=1)
            feat_map = feat_map.mul(255).round().div(255)
            feat_map = feat_map.fill_(fill_value)
        return feat_map