import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer1 = self._make_layer(32, 32, 2, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 128, 2, 2)
        
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 10)
        )
        
    def _make_layer(self, in_channels, out_channels, blocks, stride):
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
        x = self.avg_pool(x)
        x = x.flatten(1)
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_check(model, device, prm):
    model.train_setup(prm)
    loss = torch.nn.CrossEntropyLoss()
    inputs = torch.randn(4, 3, 32, 32, device=device)
    labels = torch.empty(4, dtype=torch.long, device=device).random_(10)
    outputs = model(inputs)
    if not isinstance(outputs, torch.Tensor):
        raise TypeError("Train function should return a torch.Tensor")
    if outputs.dim() != 2 or outputs.size(1) != 10:
        raise ValueError(
            f"Train function should return an output of shape (batch_size, 10), got {tuple(outputs.size())}"
        )
    target = labels.cpu().numpy()
    output = outputs.cpu().detach().numpy()
    loss_value = loss(outputs, labels)
    if not isinstance(loss_value, torch.Tensor):
        raise TypeError("Loss value should be a torch.Tensor")
    if not np.all(np.isfinite(loss_value.cpu().numpy())):
        raise ValueError(f"Loss value is NaN or infinite: {loss_value}")
    try:
        loss_value.backward()
    except Exception as e:
        raise ValueError(f"Loss function did not return a scalar: {e}")
    if not all(isinstance(p, torch.Tensor) and p.grad is not None for p in model.parameters()):
        raise ValueError("All model parameters should have valid gradients")

def generate_model(in_shape, out_shape, prm, device):
    """
    Generate the final model.
    """
    model = Net(in_shape, out_shape, prm, device)
    model_size_limit = 500000
    actual_params = count_params(model)
    if actual_params > model_size_limit:
        raise ValueError(f"Model is too large. Limit is {model_size_limit} params, but the model has {actual_params}.")
    return model

def attach_data_loaders(dataset, prm):
    """
    Attach data loaders to the model.
    """
    train_data = torch.utils.data.DataLoader(dataset, batch_size=prm.get('batch_size', 32), shuffle=True)
    return train_data

def train_model(model, train_data, prm):
    """
    Train the model for one epoch.
    """
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def run_training_loop(dataset, prm):
    """
    Run training loop with a single epoch of training.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = generate_model(dataset.tensors[0].shape, dataset.tensors[1], prm, device)
    train_data = attach_data_loaders(dataset, prm)
    train_model(model, train_data, prm)
    return model


def get_model_input_shape(dataset):
    """
    Get the input shape for the model.
    """
    # This is the expected input shape for the model.
    return (3, 32, 32)

def get_hyperparameters(dataset):
    """
    Get the hyperparameters for the model.
    """
    return {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.2}

def get_dataset_properties(dataset):
    """
    Get the dataset properties.
    """
    return {'num_classes': 10, 'channels_first': True}

def create_model(dataset, prm):
    """
    Create and return the PyTorch model.
    """
    in_shape = get_model_input_shape(dataset)
    out_shape = (get_dataset_properties(dataset)['num_classes'],)
    hp = get_hyperparameters(dataset)
    return run_training_loop(dataset, hp)