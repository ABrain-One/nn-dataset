import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden guidance
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(1024, num_classes)
        )

        self._initialize_weights()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x, inplace=True)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Define input resolution based on the first Conv2d layer's kernel size and padding
        return [32, 32]  # This should be [height, width] for channels-first input (C, H, W)

    def get_output_features(self):
        # Define output features based on the last non-flatten layer before the classifier
        return 32 * 6 * 6  # This should match the input features of the first Linear layer in the classifier

    def get_spatial_dimensions(self, in_shape):
        # Calculate spatial dimensions after maxpool and avgpool (assuming in_shape is channels-first C, H, W)
        # (in_channels, input_height, input_width) -> (output_height, output_width)
        input_size = torch.tensor([in_shape[1]], dtype=torch.float)
        layer_info = [(32, 3, 3, 1, 1), (2, 2, 0, 0), (6, 2, 0, 0)]  # (out_channels, kernel_size, stride, padding)
        for (out_channels, kernel_size, stride, padding) in layer_info:
            if isinstance(kernel_size, tuple):
                kernel_size = kernel_size[0]
            padding = padding if isinstance(padding, tuple) else (padding, padding)
            input_size = torch.nn.functional.conv2d(input_size.view(1, 1, *input_size),
                                                    torch.nn.functional.pad(torch.eye(out_channels), padding, value=0).view(1, out_channels, 1, 1),
                                                    stride=stride).squeeze()
        return input_size.tolist()