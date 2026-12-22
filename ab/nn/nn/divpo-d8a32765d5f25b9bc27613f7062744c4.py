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
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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

    def get_output_shape(self):
        # Dummy input with shape (batch, channels, height, width)
        dummy_input = torch.zeros(1, self.in_channels, 32, 32, device=self.device)
        with torch.no_grad():
            return tuple(self(dummy_input).shape)

    def get_structure(self):
        blocks = []
        for layer in self.children():
            if isinstance(layer, nn.Sequential) or isinstance(layer, nn.ModuleList):
                blocks.extend(list(layer))
            else:
                blocks.append(layer)
        return blocks

    def to_device(self, device):
        self.to(device)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.to_device(device)
    net.train_setup(prm)

def get_train_data(batch_size):
    # Dummy CIFAR-10 dataset for the purpose of shaping the input
    # The actual training data will be provided during net.learn()
    input_shape = (3, 32, 32)  # channels-first (C, H, W)
    dummy_dataset = torch.rand(*input_shape, size=(batch_size,))
    return torch.utils.data.DataLoader(dummy_dataset, batch_size=batch_size, shuffle=True)

def learn(net, train_data):
    # This function is called once to train the model
    # It should handle the full training loop and dataset creation
    # No need to return anything
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1):  # Training loop for 1 epoch
        net.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()

def create_model(in_shape, out_shape, prm):
    # This is the entry point for model generation
    # It should create and return a new instance of Net
    # with the given input shape, output shape, and hyperparameters
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model_size = model.count_params()
    assert model_size <= 500000, "Model size exceeds the limit"
    return model

def get_output_shape(model):
    # This function should return the output shape of the model
    # For a new model with in_channels=3, the output shape should be (num_classes,)
    # For an existing model with fixed input channels, the output shape should match the target dataset labels
    return (10,)  # Example output shape for CIFAR-10

def get_loss_fn():
    # This function should return a loss function suitable for the model
    return nn.CrossEntropyLoss()

def get_optimizer(model, prm):
    # This function should return an optimizer instance for the model
    # It should use the hyperparameters from prm (like 'lr' and 'momentum')
    return torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))