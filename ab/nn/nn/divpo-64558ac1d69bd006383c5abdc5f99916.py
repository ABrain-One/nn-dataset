import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_hyperparameters(self):
        return {'lr': 0.01, 'momentum': 0.9}

    def get_dropout(self):
        return 0.5

    def get_input_resolution(self):
        # This is the only place where we can use in_shape[0] (channel count)
        return 32, 32  # C x H x W, matches expected in_shape format

    def get_memory_budget(self):
        # Estimate based on average parameters per channel
        total_params = self.count_params()
        channels = 32  # from first conv layer
        total_channels = total_params // (32 * 3 * 3 + 32)
        return total_channels * 3 * 32 * 32

    def get_latency_budget(self):
        # Optimized for edge-friendly latency
        return 0.5

    def is_low_latency(self):
        # Optimized for edge-friendly latency
        return True

    def is_low_power(self):
        # Optimized for edge-friendly power
        return True

    def get_runtime_params(self):
        # Example: {'image_size': 32, 'crop_size': 28, 'scale_size': 40}
        return {'image_size': 32, 'crop_size': 28, 'scale_size': 40}

    def get_image_augmentations(self):
        # Example: [transforms.RandomResizedCrop(32), transforms.RandomHorizontalFlip()]
        return [
            nn.Upsample(size=(32, 32), mode='bilinear', align_corners=False),
            nn.RandomErasing(p=0.25, scale=(0.02, 0.25), ratio=(0.3, 3.3), value='random')
        ]

    def get_train_transforms(self, image_size):
        # Example: transforms.Compose([
        #     transforms.RandomResizedCrop(image_size),
        #     transforms.RandomHorizontalFlip(),
        #     transforms.ToTensor(),
        #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        # ])
        return nn.Sequential(
            nn.Upsample(size=(image_size, image_size), mode='bilinear', align_corners=False),
            nn.RandomErasing(p=0.25, scale=(0.02, 0.25), ratio=(0.3, 3.3), value='random'),
            nn.ToTensor(),
            nn.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )

    def get_test_transforms(self, image_size):
        # Example: transforms.Compose([
        #     transforms.Resize(image_size),
        #     transforms.ToTensor(),
        #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        # ])
        return nn.Sequential(
            nn.Resize(size=(image_size, image_size), mode='bilinear', align_corners=False),
            nn.ToTensor(),
            nn.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )