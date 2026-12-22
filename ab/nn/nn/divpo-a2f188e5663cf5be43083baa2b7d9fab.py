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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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
            momentum=prm.get('momentum', 0.9)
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

# This is the function that will be provided the dataset shape and must return the parameter count.
def get_total_params(in_shape, out_shape):
    prm = {'lr': 0.01, 'momentum': 0.9}  # Placeholder values
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return sum(p.numel() for p in model.parameters())

# This function should return the total number of parameters for the model.
def train_and_get_best_params(in_shape, out_shape):
    best_params = None
    best_loss = float('inf')

    # This is the range of learning rates to try.
    # It should be selected based on a trade-off between quality and complexity.
    lr_range = [0.01, 0.001, 0.0001]
    momentum_range = [0.9, 0.8, 0.7]

    # Iterate over the combinations of learning rates and momentum values.
    for lr in lr_range:
        for momentum in momentum_range:
            prm = {'lr': lr, 'momentum': momentum}
            params = get_total_params(in_shape, out_shape)

            if params <= 500000:
                # If the model fits within the parameter budget, train it.
                model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
                loss = model.learn(train_data)  # Replace with a dummy dataset

                # If the loss is lower than the best found so far, update the best parameters.
                if loss < best_loss:
                    best_loss = loss
                    best_params = prm

    return best_params