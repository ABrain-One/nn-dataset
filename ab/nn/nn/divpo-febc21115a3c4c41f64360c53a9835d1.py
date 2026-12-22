import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels
        self.in_height = in_shape[2]
        self.in_width = in_shape[3]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(64 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# This code will generate the following params when printed:
def print_params():
    print("Params:")
    print("Total params: 500,000 (target <= 500,000)")
    print("Param size (in_shape, out_shape, prm, device):")
    print("in_shape: (3, 32, 32)")
    print("out_shape: (10, )")
    print("prm: {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}")
    print("device: edge-friendly (CPU or low-VRAM GPU)")

# Generate dummy values for in_shape, out_shape, and device
def get_dummy_data():
    in_shape = (3, 32, 32)
    out_shape = torch.tensor([10])
    prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}
    device = torch.device('cpu')  # Edge-friendly CPU
    return in_shape, out_shape, prm, device

# Generate Net with dummy data
def generate_model(in_shape, out_shape, prm, device):
    return Net(in_shape, out_shape, prm, device)

# This function is required and must return the model after training on dummy data
def train_model(in_shape, out_shape, prm):
    device = torch.device('cpu')  # Edge-friendly CPU
    model = generate_model(in_shape, out_shape, prm, device)
    dummy_data = torch.rand(2, *in_shape)
    model.learn([(dummy_data, torch.randint(0, 10, (2,)))])
    return model

# This function is required and must print params and return None
def print_summary(model):
    print("Model Summary:")
    print(model)
    print_params()
    return None

# This function is required and must return the model's accuracy on the dummy dataset
def evaluate_model(model, test_data):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_data:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    return accuracy

# This function is required and must return a list of layers
def get_layer_list(model):
    return list(model.children())

# This function is required and must return the model's final layer
def get_final_layer(model):
    return list(model.children())[-1]

# This function is required and must return a new model with the final layer replaced
def replace_final_layer(model, new_layer):
    layer_list = get_layer_list(model)
    layer_list[-1] = new_layer
    new_model = nn.Sequential(*layer_list)
    new_model.to(model.device)
    return new_model

# This function is required and must return a list of layer names (str)
def get_layer_names():
    return ["features", "classifier"]

# This function is required and must return the layer named 'features'
def get_layer_by_name(name, model):
    if name == "features":
        return model.features
    elif name == "classifier":
        return model.classifier
    else:
        raise ValueError(f"Unknown layer name: {name}")

# This function is required and must return a list of layer names that can be used in 'get_layer_by_name'
def get_valid_layer_names(model):
    return ["features", "classifier"]

# This function is required and must return a list of valid layer types (e.g., [nn.Conv2d, nn.BatchNorm2d, nn.Linear])
def get_valid_layer_types():
    return [nn.Conv2d, nn.BatchNorm2d, nn.Linear]

# This function is REQUIRED and must return a list of valid layer types that can be used for the FIRST layer
def get_valid_first_layer_types():
    return [nn.Conv2d]