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
            # e.g. block(in_channels, out_channels, 3, 1, 1, 1),
            #      block(out_channels, out_channels, 3, 1, 1, 1),
            # ... repeat above block pattern 2-3 times

            # Final adaptive average pooling and fully connected layer
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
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

# Edge-friendly inverted residual block (simplified example)
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio, act_layer):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.act = act_layer
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        exp_channels = in_channels * expand_ratio
        if expand_ratio != 1:
            layers.append(conv_bn(in_channels, exp_channels, kernel_size=1))
            layers.append(self.act)
        layers.extend([
            # dw
            conv_bn(exp_channels, exp_channels, kernel_size, stride=stride, groups=exp_channels),
            self.act,
            # pw
            conv_bn(exp_channels, out_channels, kernel_size=1),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

def conv_bn(in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels)
    )

# Calculate total params
def check_params(net):
    return sum(p.numel() for p in net.parameters())

# Design criteria
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Design1:
    def __init__(self, in_shape, out_shape, prm):
        self.net = Net(
            in_shape, out_shape, prm, device)
        self.target_params = 500000
        self._verify_params()

    def _verify_params(self):
        print("Validating design against parameter count...")
        try:
            params = check_params(self.net)
            assert params <= self.target_params, f"Model is too large by {params - self.target_params} params."
            print("Validated successfully!")
        except AssertionError as e:
            print(f"Design1 validation failed: {e}")
        except Exception as e:
            print(f"An unexpected error occurred during Design1 validation: {e}")

    def architecture(self):
        return self.net

Design = Design1