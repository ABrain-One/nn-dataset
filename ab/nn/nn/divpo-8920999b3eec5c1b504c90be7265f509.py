import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  
        self.num_classes = out_shape[0]  
        self.features = nn.Sequential(
            Block(self.in_channels, 32, kernel_size=3, padding=1, stride=1),
            Block(32, 64, kernel_size=3, padding=1, stride=2),
            Block(64, 128, kernel_size=3, padding=1, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)
        self.criteria = nn.CrossEntropyLoss()
        self.optimizer = None

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(features={self.features}, num_classes={self.num_classes}, device={self.device})'
    def __str__(self):
        return self.__repr__()
    def __sizeof__(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    def __del__(self):
        print('Net deleted')

def check_shape(shape):
    assert isinstance(shape, (list, tuple))
    assert len(shape) in {3, 4}
    assert isinstance(shape[0], int)
    assert isinstance(shape[1], int) and shape[1] in {1, 3}
    assert isinstance(shape[2], int) and shape[2] > 0
    if len(shape) == 4:
        assert isinstance(shape[3], int) and shape[3] > 0

def validate_prm(prm):
    assert isinstance(prm, dict)
    assert all(isinstance(k, str) for k in prm.keys())
    assert all(isinstance(v, (int, float)) for v in prm.values())

def configure_model_for_cifar100(model):
    assert isinstance(model, Net)
    assert hasattr(model, 'features') and isinstance(model.features, nn.Sequential)
    assert hasattr(model, 'classifier') and isinstance(model.classifier, nn.Linear)
    assert hasattr(model, 'criteria') and isinstance(model.criteria, nn.Module)
    assert hasattr(model, 'optimizer') and isinstance(model.optimizer, torch.optim.SGD)
    
    # Ensure the model uses BatchNorm2d and ReLU
    for layer in model.features:
        assert isinstance(layer, Block)
        assert isinstance(layer.layer[1], nn.BatchNorm2d)
        assert isinstance(layer.layer[2], nn.ReLU)
    
    # Ensure the classifier uses a valid output feature count
    in_features = model.classifier.in_features
    assert in_features == 128 * 6 * 6, in_features
    
    # Ensure the model uses the correct number of classes
    assert model.num_classes == 100, model.num_classes
    
    # Ensure the optimizer uses the correct parameters
    assert model.optimizer.param_groups[0]['lr'] == 0.01, model.optimizer.param_groups[0]['lr']
    assert model.optimizer.param_groups[0]['momentum'] == 0.9, model.optimizer.param_groups[0]['momentum']
    
    # Ensure the model has a valid size
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params <= 500000, params

def create_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    validate_prm(prm)
    
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    model.to('cpu')
    
    dummy_input = torch.randn(in_shape)
    torch.onnx.export(model, dummy_input, "temp.onnx", verbose=False)
    model.load_state_dict(torch.load("temp.onnx"))
    os.remove("temp.onnx")
    
    configure_model_for_cifar100(model)
    return model