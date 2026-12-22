import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise separable convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        
        # Compute output size after series of convolutions
        conv_out_size = self._compute_conv_output_size(self.image_size, kernel_size=3, stride=1, padding=1, groups=self.in_channels)
        conv_out_size = self._compute_conv_output_size(conv_out_size, kernel_size=3, stride=2, padding=1, groups=self.in_channels)
        conv_out_size = self._compute_conv_output_size(conv_out_size, kernel_size=3, stride=1, padding=1)
        conv_out_size = self._compute_conv_output_size(conv_out_size, kernel_size=3, stride=2, padding=1, groups=self.in_channels)
        self.conv_out_size = conv_out_size
        
        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.sep_conv1 = DepthwiseSeparableConv(32, 64, kernel_size=3, stride=2, padding=1)
        self.sep_conv2 = DepthwiseSeparableConv(64, 128, kernel_size=3, stride=2, padding=1)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, self.num_classes)
        self.train_setup(prm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = torch.nn.functional.relu(x)
        x = self.sep_conv1(x)
        x = torch.nn.functional.relu(x)
        x = self.sep_conv2(x)
        x = torch.nn.functional.relu(x)
        x = self.avg_pool(x)
        x = x.view(x.shape[0], -1)
        return self.classifier(x)

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    @staticmethod
    def _compute_conv_output_size(
        h_w: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
    ) -> int:
        """
        Utility function to compute the spatial dimensions of a tensor after applying a convolutional operation.
        """
        return int((h_w + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1)