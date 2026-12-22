import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Follow the new channel guidance
        self.num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Dummy tensor to pass through the stem and start of the first layer
        dummy_input = torch.zeros((1, self.in_channels, 32, 32), device=self.device)
        x = self.stem(dummy_input)
        x = self.layer1(x)
        spatial_size = x.shape[2:]
        return spatial_size

    def get_output_size(self):
        # Calculate output feature map size after layer3 (for AvgPool input size calculation)
        spatial_size = self.get_input_resolution()
        x = torch.zeros((1, 64, *spatial_size), device=self.device)
        x = self.layer3(x)
        return x.shape[2]

    def build_dataset_transform(self, prm, train):
        channels = self.in_channels
        resize_size = self.get_output_size() * 8  # Output 8x8 feature maps for AvgPool input
        if channels == 1:
            color_trans = None
        else:
            color_trans = ('color', {'type': 'RandomOrder', 'transforms': [
                ('autoaugment', {'policy': 'v0', 'magnitude_min': 0.1, 'magnitude_max': 1.9}),
                ('randomresizedcrop', {'size': resize_size, 'scale': (0.08, 1.0), 'ratio': (0.75, 1.3333)}),
            ]})
        if train:
            return nn.Sequential(
                color_trans,
                ('pad', {'padding': 4, 'padding_mode': 'constant'}),
                ('randomperspective', {'distortion_scale': 0.2, 'fill': 0}),
                ('totensor', {'normalize': [0.4914, 0.4822, 0.4465], 'by_channel': False}),
                ('squeeze', {'dim': 1})  # Remove channel dim for grayscale
            )
        else:
            return nn.Sequential(
                ('resize', {'size': resize_size}),
                ('centerCrop', {'size': 32}),
                ('totensor', {'normalize': [0.4914, 0.4822, 0.4465], 'by_channel': False}),
                ('squeeze', {'dim': 1})  # Remove channel dim for grayscale
            )

    def auto_configure_learning_rate(self, prm, train_data):
        self.train_setup(prm)
        if train_data is None:
            # Estimate effective batch size (for LARS)
            effective_bs = 32 // (1 + 4 / 192)
        else:
            # Validate with a small subset to estimate momentum acc
            subset_size = 128
            momentum_acc = 0.0
            self.train()
            for inputs, labels in train_data:
                inputs = inputs[:subset_size]
                labels = labels[:subset_size]
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                self.optimizer.zero_grad()
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                loss.backward()
                momentum_acc += torch.sum(outputs.argmax(dim=1) == labels).item()
                if momentum_acc >= subset_size:
                    break
            effective_bs = subset_size // momentum_acc
        lr_outside_range = True
        for lr in [1e-1, 6e-2, 2e-2, 8e-3]:
            self.optimizer.param_groups[0]['lr'] = lr
            with torch.no_grad():
                for inputs, labels in train_data:
                    inputs = inputs.to(self.device)
                    labels = labels.to(self.device)
                    self.train()
                    outputs = self(inputs)
                    loss = self.criteria[0](outputs, labels)
                    grad_norm = nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                    if grad_norm < 10:  # Gradient clipping is effective
                        lr_outside_range = False
                        break
            if not lr_outside_range:
                break
        if lr_outside_range:
            lr_factor = 0.1
        else:
            lr_factor = 1.0
        new_lr = lr_factor * lr_outside_range * effective_bs / 256
        return {'lr': new_lr, 'momentum': 0.9}