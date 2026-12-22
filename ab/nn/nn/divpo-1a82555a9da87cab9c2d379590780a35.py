import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        
        self.features = nn.Sequential(
            Block(in_channels, 64),
            nn.MaxPool2d(2, 2),
            
            Block(64, 128, stride=2),
            Block(128, 128),
            
            Block(128, 256, stride=2),
            Block(256, 256),
            
            Block(256, 512, stride=2),
            Block(512, 512),
            
            nn.AdaptiveAvgPool2d((6, 6))
        )
        
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)
        
        self.criteria = nn.CrossEntropyLoss()
        self.optimizer = None
        
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

# This is the entry point of the model. It defines the entire network.
def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    # This is the maximum number of parameters allowed. Ensure that this model does not go over it.
    _ = model.features.apply(lambda x: x if isinstance(x, nn.BatchNorm2d) else nn.BatchNorm2d(x.out_channels))
    
    # This function should return the constructed neural network model.
    return model