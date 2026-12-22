import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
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
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

    def summary(self):
        return str(self)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

    def to_device(self, device):
        self.to(device)

    def train(self, mode=True):
        super(Net, self).train(mode)
        if mode:
            self.conv1.train()
        else:
            self.conv1.eval()

    def __str__(self):
        return f'Edge-friendly CIFAR10 model with <= 500K params\n{self.conv1}\nBatchNorm2d(32)\nReLU\nMaxPool2d(kernel_size=2)\nAdaptiveAvgPool2d((6, 6))\n{self.classifier}'

    def get_input_resolution(self):
        # Define the input resolution based on the first layer's output size
        # This is a simplification for a 32x32 input, but you can add more complex logic if needed
        return 32

    def get_output_shape(self):
        # Define the output shape of the model
        # This should match the expected input shape of the next block or module
        in_channels = 32  # This is the output channels of the first conv layer
        height = 6  # This is the height after adaptive average pooling
        width = 6  # This is the width after adaptive average pooling
        return (in_channels, height, width)

    def get_loss_fn(self):
        # Define the loss function for training
        return nn.CrossEntropyLoss()

    def get_optimizer(self, prm):
        # Define the optimizer for training
        lr = self.get_learning_rate(prm)
        return torch.optim.SGD(self.parameters(), lr=lr, momentum=prm.get('momentum', 0.9))

    def get_learning_rate(self, prm):
        # Define the learning rate for training
        return prm.get('lr', 0.01)

    def get_scheduler(self, prm):
        # Define the learning rate scheduler for training
        lr = self.get_learning_rate(prm)
        return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.9)

    def fit(self, train_data, prm):
        self.train_setup(prm)
        self.learn(train_data)
        self.to_device('cpu')  # Move the model back to CPU after training

    def eval_forward(self, x):
        # Forward pass for evaluation
        # This method should not include any training-specific operations like dropout
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        # Full forward pass
        # This method should include training-specific operations like dropout
        return self.classifier(self.eval_forward(x))

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model.to(device)
Stake: 1.0000000000000000e+03