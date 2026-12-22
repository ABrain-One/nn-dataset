import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    """
    Custom block for the first layer of the net.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        return self.block(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.blocks = nn.Sequential(
            Block(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            Block(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            Block(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        )
        self.classifier = nn.Linear(128, out_shape[0])

    def forward(self, x):
        # This is the ONLY part where you should use in_shape:
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))
        return self.classifier(x)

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
            self.optimizer.step()

# Auto-generated error message to show the proposed training loss (optional).
msg = "Fast training loss: 12.937 (NAD/s). 10% epoch 1.63 (1.06) in 4.97, 3.17/epoch (1.27/step)."
if msg: print(f"ERROR EXAMPLE: {msg}")