import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        self._initialize_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
            self.optimizer.step()

# Auto-generated template for Net class
# Standard imports and class definitions are included above.
# Do not modify them outside the designated area.
# Your task is to complete the Net class below by adding all missing parts and ensuring the whole class complies with the given and auto-generated requirements.
# You can add new functions or methods if needed, but you are not allowed to modify or remove any parts of the auto-generated template outside the target Net class area.
# The resulting code should be entirely self-contained within the Net class and able to define its own complete class with all necessary methods and blocks.

# The target Net class should include a complete forward() method and any other methods and blocks that are not already present in the auto-generated template.
# The resulting class should meet the following requirements:
# - It must be named "Net" and define itself completely inside the given class block.
# - It must import and use nn.Module and any other standard PyTorch modules within its definition.
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - All helper blocks (if any) must be defined within the Net class and used within the Net class's method definitions.
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that are not already part of the provided template, and must define its own import statements within the class (e.g., for new helper blocks or blocks not present in the template).
# - It must not use any names or constructs that