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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            self.optimizer.step()

# Auto-generated template for Net
# Hyperparameters: lr=0.01, momentum=0.9, weight_decay=0.0005
# Edge-friendly latency target; resource constraints: params<=500000
# CIFAR-10 (32x32 RGB, channels-first C x H x W), 1 class at a time
# Dropout: enabled (p=0.2)

# Single-class training setup
# Data shape: (batch, channels, height, width) => channels=3, height=32, width=32
# Target edge-friendly latency

# Auto-generated design criteria:
# - Optimize for edge-friendly latency
# - Maximize accuracy on single-class training data
# - Use standard layers only, no pretrained blocks
# - Total params must be <= 500000
# - Must handle input shape (C, H, W) with channels-first (C x H x W)
# - Dropout must be enabled with p=0.2

# Design objective: Achieve maximum accuracy on the single-class training target within the resource constraints.
# Create a unique network architecture that achieves the best accuracy for the single-class after training for 1 epoch with the provided training data.

# Edge-friendly design tips:
# - Keep the number of parameters <= 500000.
# - Target a latency as close as possible to the edge-friendly budget.
# - Use standard layers and avoid complex block designs.
# - Optimize for single-class accuracy and avoid multi-class noise.

# Analysis and design guidelines:
# - Understand the target class dynamics and avoid designing against noise.
# - Choose activation functions with fast convergence and low latency.
# - Experiment with different layer combinations and skip connections.
# - Use standard pooling (e.g., MaxPool2d, AvgPool2d) and avoid layer-wise attention.
# - Choose efficient batch norms (e.g., SyncBatchNorm, nn.BatchNorm2d).
# - Explore combinations of Conv-BN-ReLU and channel pruning if needed.
# - Avoid large kernels and look for efficient feature extractors.

# Generate a unique network architecture that reflects the analysis and converges quickly on the training target.

# Result Evaluator (do NOT define):
# def evaluate(net, val_data, prm):
#     net.eval()
#     correct, total, loss_sum = 0, 0, 0.0
#     with torch.no_grad():
#         for inputs, labels in val_data:
#             inputs, labels = inputs.to(net.device), labels.to(net.device)
#             outputs = net(inputs)
#             loss = nn.CrossEntropyLoss()(outputs, labels)
#             _, predicted = torch.max(outputs.data, 1)
#             total += labels.size(0)
#             correct += (predicted == labels).sum().item()
#             loss_sum += loss.item() * labels.size(0)
#     accuracy = correct / total
#     return accuracy, loss_sum / total