import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 3, kernel_size=3, padding=1)  # Increase in channels from 1 to 3
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)  # Define the convolutional layer
        self.bn = nn.BatchNorm2d(32)  # Batch normalization layer
        self.act = nn.ReLU(inplace=True)  # ReLU activation function
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False)  # Second convolutional layer
        self.bn2 = nn.BatchNorm2d(64)  # Batch normalization layer
        self.act2 = nn.ReLU(inplace=True)  # ReLU activation function
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # Adaptive average pooling
        self.classifier = nn.Linear(64, out_shape[0])  # Classifier for classification task
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)  # Loss criterion
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)  # Convert input channels to 3
        x = self.conv(x)  # First convolution
        x = self.bn(x)  # Batch normalization
        x = self.act(x)  # Activation
        x = self.conv2(x)  # Second convolution
        x = self.bn2(x)  # Batch normalization
        x = self.act2(x)  # Activation
        x = self.avgpool(x)  # Pooling
        x = torch.flatten(x, 1)  # Flatten the tensor
        x = self.classifier(x)  # Classification
        return x  # Return the output

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)  # Move the model to the specified device

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        self.train()  # Set the model to training mode
        for inputs, labels in train_data:  # Iterate over the batches of data
            inputs, labels = inputs.to(self.device), labels.to(self.device)  # Move data to the specified device
            self.optimizer.zero_grad()  # Zero the gradients
            outputs = self(inputs)  # Forward pass
            loss = self.criteria[0](outputs, labels)  # Compute the loss
            loss.backward()  # Backward pass
            self.optimizer.step()  # Update the parameters