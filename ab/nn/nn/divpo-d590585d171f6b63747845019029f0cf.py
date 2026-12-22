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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def from_pretrained(self, pretrained_model_name_or_path, training_mode=True):
        # This method should be empty since it's not allowed to use pretrained weights
        pass

    def get_input_size(self):
        # This method should return the expected input size (C, H, W)
        # For CIFAR-10, the expected input size should be (3, 32, 32)
        return (3, 32, 32)

    def check_input_format(self, x):
        # This method should check if the input tensor x has the correct format
        # For CIFAR-10, the expected input format is (N, C, H, W)
        return x.shape[1] == 3 and x.shape[2] == 32 and x.shape[3] == 32

    def to_half_precision(self):
        # This method should convert all layers to use half-precision (float16)
        self.conv1 = self.conv1.to(dtype=torch.float16)
        self.bn1 = self.bn1.to(dtype=torch.float16)
        self.classifier[1] = self.classifier[1].to(dtype=torch.float16)
        self.classifier[3] = self.classifier[3].to(dtype=torch.float16)