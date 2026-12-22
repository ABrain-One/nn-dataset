import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        
        super().__init__()
        
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.features = nn.Conv2d(self.in_channels, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.d1 = nn.Conv2d(32, 16, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.d2 = nn.Conv2d(16, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.dropout = nn.Dropout2d(0.5)
        self.classifier = nn.Linear(32, self.num_classes)
        
        self.learning_rate = prm.get("lr", 0.01)
        self.momentum = prm.get("momentum", 0.9)
        
        
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = nn.functional.relu(self.d1(x))
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.dropout(x)
        x = nn.functional.relu(self.d2(x))
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = x.mean(dim=-1).mean(dim=-1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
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

    def state_dict(self, *args, **kwargs): return super().state_dict(*args, **kwargs)
    def load_state_dict(self, *args, **kwargs): super().load_state_dict(*args, **kwargs)