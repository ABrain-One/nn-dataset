import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # 3 for CIFAR-10
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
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
            momentum=self.momentum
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Define a dummy input for forward pass to find the actual input resolution
        dummy_input = torch.zeros((1, self.in_channels, 32, 32), device=self.device)
        with torch.no_grad():
            dummy_output = self.features(dummy_input)
        spatial_size = dummy_output.shape[2:]
        return spatial_size[0], spatial_size[1]  # return height, width

    def get_output_shape(self):
        height, width = self.get_input_resolution()
        return [(self.num_classes, height, width)]

    def get_hyperparameters(self):
        return {'lr': self.learning_rate, 'momentum': self.momentum}

def train_loop(model, data_loader, prm, device):
    model.train_setup(prm)
    for inputs, labels in data_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        model.learn(zip(inputs, labels))
    return model

def get_input_shape(input_size):
    # This function should return a tuple (C, H, W) for the first convolution layer
    # based on the input_size (expected by PyTorch's forward method)
    return (3, *input_size[1:]) if len(input_size) == 4 else (3, 32, 32)

def closest_shape(shape, max_dims=3):
    # Find the closest multiple of 16 for each dim (H, W) up to max_dims
    new_shape = []
    for dim in shape[:max_dims]:
        new_dim = dim
        while new_dim % 16 != 0:
            new_dim -= 1
        new_shape.append(new_dim)
    return tuple(new_shape)

def calculate_output_shape(input_shape, model):
    # Use the model to get the output shape of the first layer
    dummy_input = torch.zeros(1, *input_shape)
    with torch.no_grad():
        intermediate_output = model.features(dummy_input)
        first_layer_output_shape = intermediate_output.shape
    return (first_layer_output_shape[1], first_layer_output_shape[2], first_layer_output_shape[3])

def create_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    input_shape = get_input_shape(in_shape)
    model = Net(input_shape, out_shape, prm, device)
    model_params = model.count_params()
    
    # Check if the model has reached the maximum parameters within the limit
    if model_params > 500000:
        # If the model is too large, try to adjust the output shape to reduce the number of parameters
        new_out_shape = calculate_output_shape(input_shape, model)
        new_out_shape = closest_shape(new_out_shape)
        model = Net(input_shape, (out_shape[0], *new_out_shape), prm, device)
        model_params = model.count_params()

    # If the model is still too large after adjustments, try to adjust the input shape to reduce the number of parameters
    if model_params > 500000:
        # Adjust the input shape to be as close as possible to the maximum shape while maintaining a total area <= 32*32
        max_h = max(new_out_shape[0], new_out_shape[1])
        max_area = 32 * 32
        new_h = int(max_area / max_h)
        new_w = int(max_h * new_out_shape[1] / new_out_shape[0])
        new_input_shape = (input_shape[0], new_h, new_w)
        model = Net(new_input_shape, (out_shape[0], *new_out_shape), prm, device)

    # Create the final model with the chosen parameters
    model_train_shape = model.get_input_resolution()
    model_params = model.count_params()

    return model, model_params, model_train_shape

def define_best_hyperparameters(trial):
    return {'lr': trial.suggest_loguniform('lr', 1e-5, 1e-1), 'momentum': trial.suggest_uniform('momentum', 0.8, 0.99)}

def train(model, train_data, prm):
    device = next(model.parameters()).device
    model = train_loop(model, train_data, prm, device)
    return model

def evaluate(model, val_data):
    device = next(model.parameters()).device
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def objective(trial, in_shape, out_shape, train_data, val_data):
    prm = define_best_hyperparameters(trial)
    model, params, train_shape = create_model(in_shape, out_shape, prm)