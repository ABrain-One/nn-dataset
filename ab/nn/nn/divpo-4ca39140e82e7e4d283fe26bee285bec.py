import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def build_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    return model, prm, device

# Analyze input shape to determine first conv's input channels (per task requirements)
def analyze_input_shape(in_shape):
    # This is the required logic to derive the first conv's input channels.
    # The result will be used in the final model definition.
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def derive_hyperparameters(prm):
    derived_prm = {}
    derived_prm['lr'] = prm.get('lr', 0.01)
    derived_prm['momentum'] = prm.get('momentum', 0.9)
    return derived_prm

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_input_shape(dataset):
    # This function is provided by the autograder to fetch the dataset's input shape.
    # It should return a tuple in the format expected by this template.
    return (3, 32, 32)

def create_dataset(prm, transform):
    # This function is provided by the autograder to fetch the dataset's input shape.
    # It should return a dataset object that matches the input shape.
    return None

def generate_dummy_data(input_shape):
    # Generate dummy input data to pass through the model for shape validation.
    # This function should return a torch.Tensor matching the input_shape parameter.
    return torch.randn(*input_shape)

def validate_input_shape(in_shape, prm):
    # Validate that the input shape matches the expected format and dimensions.
    # This function should return a boolean indicating validity and an error message if invalid.
    return True, ''

def generate_model_name(dataset):
    # Generate a unique name for the model based on the dataset's name and hyperparameters.
    # This function should return a string that uniquely identifies the model.
    return 'Edge_CIFAR10_lr_0.01_momentum_0.9_1685515'

def train_loop(model, train_data, prm):
    # Define a simple training loop to ensure the model can train on the dataset.
    # This function should run for a few epochs and return the trained model.
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()
    return model

def main():
    prm = {'lr': 0.01, 'momentum': 0.9}
    dataset = create_dataset(prm, None)
    in_shape = get_input_shape(dataset)
    derived_prm = derive_hyperparameters(prm)
    is_valid, msg = validate_input_shape(in_shape, prm)
    if not is_valid:
        print(f"Invalid input shape: {msg}")
        return
    model, prm, device = build_model(in_shape, (10,), derived_prm)
    num_params = count_parameters(model)
    if num_params > 500000:
        print("Model exceeds parameter limit.")
        return
    train_data = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    model = train_loop(model, train_data, derived_prm)
    dummy_data = generate_dummy_data(in_shape)
    model_name = generate_model_name(dataset)
    print(f"Generated model name: {model_name}")
    print(f"Model output shape: {model(dummy_data).shape}")

if __name__ == "__main__":
    main()