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
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-128
            # e.g. nn.Sequential(
            #     Net._inv_res_block(32, 32, 1, 3, 1),
            #     Net._inv_res_block(32, 64, 1, 3, 2),
            #     Net._inv_res_block(64, 128, 1, 3, 2)
            # )
            # ... (repeat inverted residual blocks as needed)
            # Final adaptive average pooling and classifier
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

# Helper method for the inverted residual block (repeat as needed)
def _inv_res_block(in_channels, out_channels, stride, expand_size, act_layer):
    return nn.Sequential(
        # pointwise
        nn.Conv2d(in_channels, in_channels * expand_size, 1, 1, 0, bias=False),
        nn.BatchNorm2d(in_channels * expand_size),
        act_layer(inplace=True),
        # depthwise
        nn.Conv2d(in_channels * expand_size, in_channels * expand_size, 3, stride, 1, groups=in_channels * expand_size, bias=False),
        nn.BatchNorm2d(in_channels * expand_size),
        act_layer(inplace=True),
        # pointwise
        nn.Conv2d(in_channels * expand_size, out_channels, 1, 1, 0, bias=False),
        nn.BatchNorm2d(out_channels),
    )

# Calculate the number of parameters
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

Net = Net  # Export class name

# Example of calculated params (for reference, not part of the actual model):
# params = 500000  # Given parameter limit
# calculated_params = count_parameters(Net)  # Actual count of parameters for the model above