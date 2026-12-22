import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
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
            weight_decay=0.0001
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

# Generate a unique, small-to-medium network:
# (reference existing designs and aim for mean layer depth <= 5, MACs <= 500M)
# - Prefer less than 5 blocks in the first main path.
# - Choose layer types and block designs with high MACs/params/FLOPs per unit area.
# - Use 1x1 convolutions to reduce channel dimensionality, then expand back with 3x3s.
# - Assemble blocks with avg_out_channels <= 64 and reduce channel growth before max_pool.
# - Aim for a total parameter count <= 500000.
# - Use layer types and block designs that have higher MACs/params per unit area.
# - Use 1x1 convolutions sparingly to maintain spatial dimensions.
# - Avoid or minimize use of 3x3 convolutions (prefer 1x1 -> 3x3 expansion).
# - Choose block designs that have higher MACs/params with the same or fewer layers.
# - Occasionally use SE blocks (squeeze 1x1 -> channel // 4 -> 1x1 -> exp 1x1) for early reduction.
# - Use 1x1 convolutions to reduce channels before max_pool to keep spatial size.
# - Try including attention mechanisms (like SE blocks) early in the main path.
# - Use block designs that optimize for area-efficient feature extraction.
# - No duplicate layer types (e.g., no consecutive 3x3s, no more than one block type).
# - Ensure the resulting network is under 512x512 and has an avg_out_channels <= 64.