import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device

        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)

        # Flatten layer to convert the output of the convolutional layers into a vector
        self.flatten = nn.Flatten()

        # Calculate the size of the flattened layer
        self.fc_input_size = self._get_conv_output(in_shape)

        # Fully connected layer to classify the images
        self.fc1 = nn.Linear(self.fc_input_size, 512)
        self.fc2 = nn.Linear(512, out_shape[0])

        self.learn_rate = prm.get('lr', 0.001)
        self.momentum = prm.get('momentum', 0.9)

    def _get_conv_output(self, shape):
        batch_size = shape[0]
        input = torch.rand(batch_size, *shape[1:])
        output_feat = self._forward_conv(input)
        n_size = output_feat.data.view(batch_size, -1).size(1)
        return n_size

    def _forward_conv(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.conv3(x)
        x = self.relu(x)
        return x

    def forward(self, x):
        x = self._forward_conv(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.learn_rate, momentum=self.momentum)
        self.criteria = (nn.CrossEntropyLoss(),)

    def learn(self, train_data):
        for data, target in train_data:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self(data)
            loss = self.criteria[0](output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()