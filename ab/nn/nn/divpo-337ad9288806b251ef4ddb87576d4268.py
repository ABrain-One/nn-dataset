import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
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


def train_loop(model, train_data, prm):
    model.train_setup(prm)
    for epoch in range(prm.get('epochs', 1)):
        model.learn(train_data)
        if epoch % prm.get('log_interval', 10) == 0 and epoch != 0:
            print(f'Epoch {epoch}, Loss: {model.criteria[0].loss}')
    return model

def check_shape_forward(self, x):
    return self.forward(x).shape

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def evaluate_model(model, in_shape, out_shape, prm):
    example_input = torch.randn(in_shape)
    model(example_input)  # Check for input compatibility
    final_shape = model.check_shape_forward(example_input)
    assert final_shape.index(out_shape[0]) != -1, "Output shape mismatch"
    total_params = count_params(model)
    print(f"Total Parameters: {total_params}")
    return total_params

def train(in_shape, out_shape, prm):
    prm = {k: prm[k] for k in sorted(prm, key=lambda x: int(x) if x.isdigit() else x)}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['epochs'] = 1
    prm['log_interval'] = 1
    in_shape_eval = (in_shape[0], 3, in_shape[2], in_shape[3]) if in_shape[1] == 3 else in_shape
    prm['lr'] = 0.001  # Override default lr for faster convergence
    prm['momentum'] = 0.9  # Use momentum to stabilize training
    prm['weight_decay'] = 0.0005  # Regularization to prevent overfitting
    prm['dropout'] = 0.2  # Dropout to prevent overfitting
    in_channels = in_shape_eval[1]
    prm['in_channels'] = in_channels
    model_size = evaluate_model(model, in_shape_eval, out_shape, prm)
    return train_loop(model, None, prm), model_size