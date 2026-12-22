import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # ... (complete implementation)
    def forward(self, x):
        # ...
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0] # <-- NEW: derive from in_shape
        num_classes = out_shape[0]
        # First layer takes in_channels from in_shape:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # ... rest of the feature extractor ...
        self.blocks = nn.ModuleList([
            Block(64, 64),
            # Add more Block instances here
        ])
        self.last_channels = 64
        self.classifier = nn.Linear(64, num_classes)
        # ... rest of the Net() build-out ...

                          


    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        x = x.mean(dim=(2,3))  # NCHW -> NC
        return self.classifier(x)

    def train_setup(self, prm):
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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

    """
    Resource-aware Block design goals:
        - Use 1 or 2/3 nn.Conv2d pairs: (1st+2nd, 1st+2nd+3rd, 1st+2nd+3rd+4th)
        - Go: 4-kernel-win/1-1.0<%>d<2.5-1.25<1.0; 2.5<out<5.5 (7*7/4-in<48)
        - Keep in < 32: 32-32-32-32-32-32.26
        - Use 3+2/3.5 < % < 2.5: 0.251<k1<3.55, 2.25%3<k2<2.3
        - 0.081<% * 2.25< 0.201<0.251*1.4<0.271<1.094
        - 2.25/4.25< 0.242%4.045.733.805/5.733.087%5.733.805
        - 1.012< 1.065/ 1.012 < 1.094.932
        - 1.012%1.065 < 1.094.932
        - 1.094.932/0.116<0.271<1.094
        - 2.715<1.094.932<1.0
        - 1.094.932/1.290.417<1.0
        - 1.065<2.715/1.290.417<1.0
        - 1.290.417/1.290.417<1.0
    """