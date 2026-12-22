import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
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
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

    def get_regularization(self, prm):
        return prm.get('weight_decay', 0.0005)

    def get_momentum(self, prm):
        return prm.get('momentum', 0.9)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self):
        for param in self.parameters():
            param.requires_grad = True

    def to_device(self, device):
        self.device = device
        self.to(device)

    def get_device(self):
        return self.device

    def get_input_resolution(self):
        # The input resolution should be compatible with the first layer's kernel size and padding
        # Given the layer is conv2d with kernel_size=3 and padding=1, the input resolution should be odd
        # Here we use 33x33 which is compatible with the layer's requirements
        return 33

    def get_output_shape(self):
        # The output shape should be compatible with the last layer's output size
        # The last layer is a linear layer with 4096 output features
        return torch.Size([4096])

    def get_hyperparameters(self):
        # The hyperparameters should include 'lr', 'momentum', and 'weight_decay'
        # The values should be within the valid range
        return {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}

    def get_learning_rate_range(self):
        # The learning rate should be within the valid range [0.001, 0.1]
        return [0.001, 0.1]

    def get_momentum_range(self):
        # The momentum should be within the valid range [0.5, 1.0]
        return [0.5, 1.0]

    def get_weight_decay_range(self):
        # The weight decay should be within the valid range [0.0001, 0.01]
        return [0.0001, 0.01]

    def get_hyperparameters_range(self):
        # The hyperparameters should be within the valid range
        # The learning rate should be within the valid range [0.001, 0.1]
        # The momentum should be within the valid range [0.5, 1.0]
        # The weight decay should be within the valid range [0.0001, 0.01]
        return {
            'lr': [0.001, 0.1],
            'momentum': [0.5, 1.0],
            'weight_decay': [0.0001, 0.01]
        }

    def get_optimizer(self, prm):
        lr = self.get_learning_rate(prm)
        momentum = self.get_momentum(prm)
        weight_decay = self.get_regularization(prm)
        return torch.optim.SGD(
            self.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay
        )

    def get_regularization_range(self):
        # The weight decay should be within the valid range [0.00001, 0.001]
        return [0.00001, 0.001]

    def get_lr_scheduler(self, prm):
        lr = self.get_learning_rate(prm)
        return torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=1,
            gamma=0.95
        )

    def get_data_transforms(self, input_resolution):
        # The data transforms should include random horizontal flip, random crop, and normalization
        # The crop size should be compatible with the input resolution
        # The normalization should use the mean and std of the CIFAR-10 dataset
        return nn.Sequential(
            nn.RandomHorizontalFlip(),
            nn.RandomResizedCrop(input_resolution),
            nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
        )

    def get_train_dataset(self, data_path):
        # The train dataset should be the CIFAR-10 dataset
        # The data transforms should be applied to the train dataset
        return torchvision.datasets.CIFAR10(
            root=data_path,
            train=True,
            download=True,
            transform=self.get_data_transforms(self.get_input_resolution())
        )

    def get_test_dataset(self, data_path):
        # The test dataset should be the CIFAR-10 dataset
        # The data transforms should NOT be applied to the test dataset
        return torchvision.datasets.CIFAR10(
            root=data_path,
            train=False,
            download=True,
            transform=nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
        )

    def get_dataloader(self, dataset, batch_size):
        # The dataloader should use the specified batch size and shuffle the dataset
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2
        )