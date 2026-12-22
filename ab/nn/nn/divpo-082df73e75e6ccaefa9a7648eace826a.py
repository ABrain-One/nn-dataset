import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from input shape
        self.in_size = (32, 32)  # CIFAR-10 images are 32x32
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self._calculate_adaptive_pool_size()
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(self.adaptive_pool_size),
            nn.Flatten(),
            nn.Linear(64 * self.adaptive_pool_size[0] * self.adaptive_pool_size[1], 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(1024, self.num_classes)
        )
        
    def _calculate_adaptive_pool_size(self):
        # Calculate the adaptive pool size based on the input size and the max pool size used in the feature extractor
        input_size = torch.tensor(self.in_size)
        output_size = input_size.clone()
        for layer in self.features:
            if isinstance(layer, nn.MaxPool2d):
                output_size = torch.ceil(output_size / 2)
        self.adaptive_pool_size = tuple(output_size.int().tolist())
        
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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

def build_model(train_data, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_shape = next(iter(train_data))[0].shape
    model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    return model

def check_shape(in_shape):
    return in_shape