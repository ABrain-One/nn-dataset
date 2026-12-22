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
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

        self.build_features(self.conv1, self.bn1, self.pool)
        self._init_weights()

    def build_features(self, *layers):
        layers_list = []
        for layer in layers:
            layers_list.append(layer)
        self.features = nn.Sequential(*layers_list)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(model, prm):
    device = torch.device('cpu')
    model.train_setup(prm)
    return model, device

def get_input_shape(model):
    return (3, 32, 32)  # Match input shape expected by model

def approx_build_time(model, input_shape):
    return 0.001

def create_model(in_shape, out_shape, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    total_params = count_params(model)
    assert total_params <= 500000, f"Total parameters: {total_params} exceed limit by {total_params - 500000}"
    return model

def run_test_case(model, in_shape):
    prm = {'lr': 0.001, 'momentum': 0.9}
    inputs = torch.randn(in_shape)
    outputs = model(inputs)
    assert outputs.shape[0] == in_shape[0], f"Batch size mismatch: expected {in_shape[0]}, got {outputs.shape[0]}"
    assert outputs.shape[1] == 10, f"Number of classes mismatch: expected 10, got {outputs.shape[1]}"
    print("Test case passed.")