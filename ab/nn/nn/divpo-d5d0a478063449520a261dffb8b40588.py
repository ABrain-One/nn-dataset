import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # use this for first conv layer
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Generate a dummy in_shape to derive the correct channels count (must be (C, H, W) channels-first)
_ = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={}, device=torch.device('cpu'))

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_shape(model, input_shape):
    try:
        with torch.no_grad():
            return model(torch.rand(*input_shape)).shape
    except Exception as e:
        print(f"Check shape failed with shape {input_shape}. Error: {e}")
        return None

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    return model, device

def learn(model, train_data):
    model.learn(train_data)

def get_model(in_shape, out_shape, prm):
    total_params = 0
    input_shape = None
    while total_params <= 500000:
        try:
            model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
            total_params = count_params(model)
            input_shape = (in_shape[1], 32, 32) if len(in_shape) == 4 else (3, 32, 32)
        except RuntimeError as e:
            print(f"Failed to build the model with params {total_params}. Error: {e}")
            raise

        if check_shape(model, input_shape) is None:
            raise ValueError(f"Failed to validate the model with input shape {input_shape}")

        print(f"Built the model with {total_params} total parameters.")
        return train_setup(model, prm)

    raise ValueError("Failed to build a model within the parameter limit.")