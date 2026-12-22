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
            nn.Dropout(p=0.2, inplace=False),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Define an example tensor that would go into the model
        # This is needed because the input resolution might change after the first layer
        test_input = torch.zeros((1, in_channels, 32, 32), device=self.device)
        # Forward through the first layer to get the correct input resolution
        test_input = self.conv1(test_input)
        spatial_size = test_input.shape[-2:]
        return spatial_size

    def get_volume(self, input_resolution):
        # Use the provided input resolution to estimate the output volume of the first layer
        # This is based on the assumption that the first layer does not change the spatial dimensions
        # and that the volume calculation is based on the input resolution only
        first_layer_output_size = self.conv1(torch.zeros(
            (1, in_channels) + tuple(input_resolution), device=self.device)).shape
        volume = first_layer_output_size[1] * first_layer_output_size[2] * first_layer_output_size[3]
        return volume

    def get_output_shape(self):
        # Define an example tensor that would go into the model
        # This is needed because the output shape might change after the first layer
        test_input = torch.zeros((1, in_channels) + self.get_input_resolution(), device=self.device)
        # Forward through the model to get the correct output shape
        test_output = self(test_input)
        output_shape = test_output.shape[1:]
        return output_shape