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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Define a dummy input with a single channel to infer the spatial resolution after the first conv layer
        dummy_input = torch.zeros(1, self.in_channels, 32, 32, device=self.device)
        with torch.no_grad():
            dummy_output = self.conv1(dummy_input)
        return dummy_output.shape[2:]

def get_volume(out_shape):
    out_channels = out_shape[0]
    in_channels = 32
    spatial_dims = (6, 6)
    return in_channels * out_channels * spatial_dims[0] * spatial_dims[1]

def get_regularization_term(prm, train_data):
    if 'weight_decay' in prm:
        decay_rate = prm['weight_decay']
        if decay_rate > 0:
            net = Net(in_shape=train_data.dataset.data[0].shape, out_shape=train_data.dataset.classes, prm=prm, device=torch.device('cpu'))
            total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
            decay_term = decay_rate * get_volume(out_shape=train_data.dataset.classes) * total_params
            return decay_term
    return 0

def configure_optimizer(model, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    weight_decay = prm.get('weight_decay', 0.0)
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

def get_regularization_term(prm, train_data):
    return get_regularization_term(prm, train_data)

def get_best_hyperparameters(prm, train_data):
    best_hyperparameters = {'lr': 0.01, 'momentum': 0.9}
    
    # Define a dummy input shape for the model
    in_shape = (3, 32, 32) if len(train_data.dataset.data[0].shape) == 3 else (1, 32, 32)
    dummy_input = torch.randn(*in_shape)
    
    # Initialize the model
    model = Net(in_shape=in_shape, out_shape=train_data.dataset.classes, prm=prm, device=torch.device('cpu')).to(torch.device('cpu'))
    optimizer = configure_optimizer(model, prm)
    
    # Train the model for a single epoch to get the best hyperparameters
    for inputs, labels in train_data:
        inputs, labels = inputs.to(torch.device('cpu')), labels.to(torch.device('cpu'))
        optimizer.zero_grad()
        outputs = model(dummy_input)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    
    # Update the best_hyperparameters with the learned values
    best_hyperparameters.update({
        'lr': prm.get('lr', 0.01),
        'momentum': prm.get('momentum', 0.9),
        'weight_decay': get_regularization_term(prm, train_data)
    })
    
    return best_hyperparameters

def train_setup(model, prm):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def count_params(model):
    return model.count_params()

def get_regularization_term(prm, train_data):
    return get_regularization_term(prm, train_data)

def get_input_resolution(model):
    return model.get_input_resolution()

def get_volume(out_shape):
    return get_volume(out_shape)

def target_architecture(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_hyperparameters = get_best_hyperparameters(prm, in_shape, out_shape, device)
    model = Net(in_shape=in_shape, out_shape=out_shape, prm=best_hyperparameters, device=device)
    train_setup(model, best_hyperparameters)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_regularization_term(prm, train_data):
    return get_regularization_term(prm, train_data)

def get_input_resolution(model):
    return get_input_resolution(model)

def get_volume(out_shape):
    return get_volume(out_shape)

def target_architecture(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_hyperparameters = get_best_hyperparameters(prm, in_shape, out_shape, device)
    model = Net(in_shape=in_shape, out_shape=out_shape, prm=best_hyperparameters, device=device)
    train_setup(model, best_hyperparameters)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_regularization_term(prm, train_data):
    return get_regularization_term(prm, train_data)

def get_input_resolution(model):
    return get_input_resolution(model)