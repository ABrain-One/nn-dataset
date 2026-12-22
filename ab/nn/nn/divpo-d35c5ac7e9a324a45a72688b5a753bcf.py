import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, n=3, r=1/2, k=3, s=1, c=32
            # e.g.:
            # InvertedResidual(32, 32, 1, [
            #     nn.Sequential(
            #         nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
            #         nn.BatchNorm2d(32),
            #         nn.ReLU6(inplace=True)
            #     ),
            #     nn.Conv2d(32, 32, kernel_size=1, stride=1, padding=0, bias=False),
            #     nn.BatchNorm2d(32),
            # ]),
            # ... repeat blocks as needed ...

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )
        self.to(device)
        self._criteria = (
            nn.CrossEntropyLoss().to(device),
        )
        params = sum(p.numel() for p in self.parameters())
        self._optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum'],
            weight_decay=0.0001
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = self._criteria
        self.optimizer = self._optimizer
        self.criterion = self._criteria[0]

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

            # Edge-friendly latency optimization (optional):
            # - Avoid heavy operations within inverted blocks.
            # - Keep backward pass simple to reduce Python overhead.
            # - Use in-place ops to reduce memory usage and peak memory.

            # Example of in-place operations within inverted blocks:
            # class InvertedResidual(nn.Module):
            #     def __init__(self, in_channels, out_channels, stride, block):
            #         ...
            #         self.conv = nn.Sequential(
            #             block(in_channels, out_channels, stride, expand_ratio),
            #             nn.BatchNorm2d(out_channels),
            #             nn.ReLU6(inplace=True)
            #         )
            #         self.use_res_connect = stride == 1 and in_channels == out_channels
            #     def forward(self, x):
            #         if self.use_res_connect:
            #             return x + self.conv(x)
            #         return self.conv(x)

            # Keep the forward pass of Net and learn method under 1000 ops to stay edge-friendly.