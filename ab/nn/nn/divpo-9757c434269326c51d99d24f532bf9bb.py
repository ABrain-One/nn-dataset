import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 1024)
        )
        self.classifier = nn.Linear(1024, num_classes)

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    def get_learning_rate(self):
        return self.optimizer.param_groups[0]['lr']
    def set_learning_rate(self, lr):
        self.optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=0.9)

    def _create_grid(self, size: tuple):
        h, w = size
        xs = torch.linspace(-1.0, 1.0, w)
        ys = torch.linspace(1.0, -1.0, h)
        z = torch.ones(h, w)
        grid = torch.stack([xs, ys, z], dim=-1)[None, ...]
        return grid

    def _gaussian_blur(self, img, kernel_size, sigma):
        return torch.nn.functional.gaussian_blur(img, kernel_size=kernel_size, sigma=sigma)

    def _warp_grid(self, size, magnitude):
        grid = self._create_grid(size)
        theta = torch.empty(size).uniform_(-magnitude, magnitude)
        theta = theta.view(1, 1, 1, -1)
        affine = torch.nn.functional.pad(theta, (0, 1), mode='constant', value=1)
        grid = torch.nn.functional.affine_grid(affine, size, align_corners=False)
        return grid

    def _warp_image(self, img, magnitude):
        size = img.shape[2:]
        grid = self._warp_grid(size, magnitude)
        warped_img = torch.nn.functional.grid_sample(img, grid, mode='bilinear', padding_mode='border', align_corners=False)
        return warped_img

    def _gaussian_blur_and_warp(self, img, magnitude):
        size = img.shape[2:]
        kernel_size = min(size)
        sigma = magnitude / kernel_size
        warped_img = self._warp_image(img, magnitude)
        blurred_img = self._gaussian_blur(warped_img, kernel_size, sigma)
        return blurred_img

    def _gaussian_blur_and_warp_and_add(self, img, magnitude):
        size = img.shape[2:]
        kernel_size = min(size)
        sigma = magnitude / kernel_size
        warped_img = self._warp_image(img, magnitude)
        blurred_img = self._gaussian_blur(warped_img, kernel_size, sigma)
        add_magnitude = torch.empty(size).uniform_(0.0, 0.03)
        add_magnitude = add_magnitude.view(1, 1, 1, -1)
        add_magnitude = add_magnitude.repeat(1, img.shape[1], 1, 1)
        return img + blurred_img * add_magnitude

    def forward_with_augmentations(self, x):
        x = self.forward(x)
        x = self._gaussian_blur_and_warp_and_add(x, magnitude=0.2)
        return x

    def __repr__(self):
        return str(self.state_dict())

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def get_epoch_size(self, dataset_size, param_momentum):
        return int(dataset_size / (1.0 - param_momentum))

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters():
        return {'lr', 'momentum'}

    def get_epoch_size(self, dataset_size, param_momentum):
        return int