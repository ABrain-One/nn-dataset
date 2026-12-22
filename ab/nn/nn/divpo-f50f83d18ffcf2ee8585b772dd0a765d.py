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
        self.dropout1 = nn.Dropout2d(p=prm.get('dropout', 0.2))
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        self._init_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(blocks - 1):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def _init_weights(self):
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
        x = self.dropout1(x)
        x = nn.functional.relu(x)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def validate(self, val_data):
        self.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_data:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total

def get_workspace_size(model, input_shape):
    input_tensor = torch.randn(*input_shape)
    return model(input_tensor).element_size() * input_tensor.shape[0]

def create_model(in_shape, out_shape, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_size = prm.get('model_size', 500000)
    dropout_prob = prm.get('dropout', 0.2)
    input_channels = in_shape[1]

    # Determine the number of channels for the first conv layer
    first_conv_channels = 3 if input_channels == 3 else input_channels

    # Calculate the number of channels for each block based on the model size
    channels = [first_conv_channels, 32, 64, 128]
    total_params = 0
    curr_channels = channels[0]

    for _ in range(1, len(channels)):
        block_params = (
            (curr_channels + 2) * (2 + 2 + 1 + 1) +
            (2 + 2) * (2 + 1 + 1) +
            (2 + 1) * 1
        )
        total_params += block_params
        if total_params > model_size:
            break
        curr_channels = channels[_]

    # Adjust the last channel to fit within the model size
    last_layer_channels = (model_size - total_params) // (6 * 6)

    # Ensure the last layer's channels are valid and not too small
    last_layer_channels = max(last_layer_channels, 32)
    last_layer_channels = min(last_layer_channels, 128)

    # Create the model
    model = Net(
        in_shape,
        out_shape,
        prm,
        device
    )
    model.layer1[-1][-1].conv = nn.Conv2d(
        channels[-2],
        last_layer_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )
    model.layer2[-1][-1].conv = nn.Conv2d(
        last_layer_channels,
        last_layer_channels * 2,
        kernel_size=3,
        stride=2,
        padding=1,
        bias=False
    )
    model.layer3[-1][-1].conv = nn.Conv2d(
        last_layer_channels * 2,
        last_layer_channels * 4,
        kernel_size=3,
        stride=2,
        padding=1,
        bias=False
    )
    model.layer1[-1][-1].bn = nn.BatchNorm2d(last_layer_channels)
    model.layer2[-1][-1].bn = nn.BatchNorm2d(last_layer_channels * 2)
    model.layer3[-1][-1].bn = nn.BatchNorm2d(last_layer_channels * 4)

    # Compute the workspace size for the first conv layer
    input_size = (in_shape[0], first_conv_channels, 32, 32)
    workspace_size = get_workspace_size(model.layer1[0], input_size)

    # Check if the workspace size exceeds the edge-friendly limit
    edge_friendly_limit = 32 * 102