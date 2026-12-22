import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise separable convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
    
    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels
        self.num_classes = out_shape[0]  # Number of target classes
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        # First convolutional layer with ReLU activation
        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.stem_act = nn.ReLU()
        self.stem_norm = nn.BatchNorm2d(32)
        self.stem_pool = nn.MaxPool2d(2, 2)
        
        # Depthwise separable convolutional blocks
        self.block1 = self._build_block(32, 64, 2, 2)
        self.block2 = self._build_block(64, 128, 2, 2)
        self.block3 = self._build_block(128, 256, 2, 2)
        self.block4 = self._build_block(256, 512, 2, 2)
        
        # Final convolution and classification
        self.conv_final = nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1)
        self.act_final = nn.ReLU()
        self.norm_final = nn.BatchNorm2d(1024)
        self.pool_final = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1024, self.num_classes)

    def _build_block(self, in_channels: int, out_channels: int, repeats: int, stride: int) -> nn.Sequential:
        layers = []
        layers += [
            DepthwiseSeparableConv(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(out_channels)
        ]
        for _ in range(repeats - 1):
            layers += [
                DepthwiseSeparableConv(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.BatchNorm2d(out_channels)
            ]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stem_act(x)
        x = self.stem_norm(x)
        x = self.stem_pool(x)
        
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        
        x = self.conv_final(x)
        x = self.act_final(x)
        x = self.norm_final(x)
        x = self.pool_final(x)
        x = x.view(x.shape[0], -1)
        return self.classifier(x)

    def train_setup(self, prm: dict):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(), 
            lr=self.learning_rate, 
            momentum=self.momentum
        )

    def learn(self, train_data: torch.utils.data.DataLoader):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()