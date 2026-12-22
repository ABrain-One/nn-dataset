import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dropout=0.0):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(in_channels, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Dropout(p=prm.get('dropout', 0.0))
        )
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)
        self.to(device)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

def check_shapes_and_types(model, input_shape, out_shape):
    assert isinstance(model, nn.Module)
    assert isinstance(input_shape, torch.Tensor)
    assert input_shape.dim() == 4
    assert input_shape.shape[1] in {1, 3}  # channels
    assert input_shape.shape[2] > 0 and input_shape.shape[3] > 0  # height, width
    assert isinstance(out_shape, tuple) and len(out_shape) == 1 and isinstance(out_shape[0], int)
    dummy_input = input_shape.clone()
    if dummy_input.shape[1] == 1:  # grayscale -> RGB
        dummy_input = torch.cat([dummy_input] * 3, dim=1)
    if list(dummy_input.shape)[1:] != [3, 32, 32]:  # reshape if needed
        dummy_input = dummy_input.view(1, 3, 32, 32)
    model.eval()
    with torch.no_grad():
        logits = model(dummy_input)
    assert isinstance(logits, torch.Tensor)
    assert logits.dim() == 2  # [N, K]
    assert logits.shape[0] == 1  # batch size should be 1
    assert logits.shape[1] == out_shape[0]  # number of classes should match