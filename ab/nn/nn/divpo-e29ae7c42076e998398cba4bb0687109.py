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
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(64 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=0.0005
        )
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Generate a unique name for the model
model_name = 'Net_cifar10_edgefriendly'

# Create a dummy model to use for architecture generation
dummy_model = Net(
    in_shape=(3, 32, 32),
    out_shape=(10,),
    prm={'lr': 0.01, 'momentum': 0.9},
    device=torch.device('cpu')
)

# Generate the actual architecture (do not include the dummy model creation code)
def generate_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    net = Net(in_shape, out_shape, prm, device)
    return net

# The generated model must meet the following requirements:
#   - use NO MORE THAN 500000 total parameters
#   - be edge-friendly (favor latency over compute)
#   - NOT use any pretrained weights
#   - use standard PyTorch layers only
#   - derive the first conv's input channels from in_shape (do NOT hardcode to 3)
#   - use prm.get('lr', 0.01) and prm.get('momentum', 0.9) for the learning rate and momentum

# The generated model should be a complete class that:
#   - includes the entire definition (do NOT include the dummy model)
#   - defines an __init__() method that accepts in_shape, out_shape, prm, device
#   - defines a forward() method that implements the model's forward pass
#   - defines a train_setup() method that sets up the model for training
#   - defines a learn() method that implements the training loop (no external optimizer)
#   - includes the complete Net class definition (do NOT include the dummy model or supporting classes outside the Net class)
#   - includes the supported_hyperparameters() function defined above
#   - does NOT include any code outside the Net class or the supported_hyperparameters() function
#   - does NOT use any external functions or methods (e.g., nn.Sequential, nn.Conv2d, nn.Linear, etc.)
#   - does NOT use any pretrained weights (only train from scratch)
#   - does NOT use any advanced techniques like attention mechanisms, position embeddings, or LayerNorm

# The generated model should be optimized to achieve the best edge-friendly latency on CIFAR-10.
# The resulting latency should be as low as possible, given the parameter constraint.