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
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, out_shape[0])
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            momentum=prm.get('momentum', 0.9)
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

# Auto-generated specification
in_channels = 3
input_size = (32, 32)
out_classes = 10
learning_rate = 0.01
momentum = 0.9
device = torch.device('cpu')

# Generate dummy data for size calculation
dummy_data = torch.randn(1, in_channels, *input_size)

# Get the output size of the layer for the next block
# (No need to create an instance of the block; get the output size from the dummy data)
block_output_size = dummy_data.shape[1]

# Define the constraint on the number of parameters
def get_num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Calculate the maximum number of parameters allowed
max_params = 500000

# Design the model around the output size restriction and parameter limit
# Since the block output size is the same as the input size (32),
# we can only use the input channels and must stay below the parameter limit.
# The edge-friendly latency budget does not apply to this specification.

# Auto-generated result for in_shape (channels-first C x H x W)
in_shape = (3, 32, 32)

# Target maximum latency (for edge devices)
target_latency = 0.05  # Adjust as needed for edge-friendly performance

# Function to calculate an estimate of forward pass time (for edge devices)
def estimate_forward_time(model, input_size):
    # Create an optimizer to estimate the forward pass time
    prm = {'lr': 1e-3, 'momentum': 0.9}
    model_edge = model(in_shape, out_classes, prm, device)
    model_edge.train_setup(prm)
    
    # Use dummy data to estimate forward pass time
    inputs = torch.randn(*input_size).to(device)
    with torch.no_grad():
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)
        start_time.record()
        _ = model_edge(inputs)
        end_time.record()
        torch.cuda.synchronize()
        forward_time_ms = start_time.elapsed_time(end_time)
    
    return forward_time_ms

# Target forward time (for edge devices)
target_forward_time_ms = target_latency * 1000  # Convert to milliseconds

# Design the model
def design_model(prm):
    num_params = 0
    net = None
    
    # Use the provided in_shape to derive the first conv's input channels
    in_channels = in_shape[1]
    
    while num_params <= max_params and net is None:
        try:
            net = Net(in_shape, out_classes, prm, device)
            num_params = get_num_params(net)
        except RuntimeError:
            net = None
    
    if net is None:
        raise RuntimeError("Failed to design a model within the parameter limit.")
    
    # Estimate the forward pass time of the designed model
    forward_time_ms = estimate_forward_time(net, dummy_data.shape)
    
    # Check if the forward pass time is within the target latency
    if forward_time_ms > target_forward_time_ms:
        raise RuntimeError("The designed model exceeds the target latency.")
    
    return net

# Entry point to generate the final model
def create_model(prm):
    return design_model(prm)