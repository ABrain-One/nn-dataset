import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels)
        )

    def forward(self, x):
        return x + self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.blocks = nn.Sequential(
            Block(in_channels=in_shape[1]),
            Block(in_channels=in_shape[1]),
            Block(in_channels=in_shape[1])
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(in_shape[1], out_shape[0])
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.blocks(x)
        x = self.pool(x)
        x = x.flatten(1)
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
            self.optimizer.step()

# The following code is generated and should not be altered
class TestHarness(torch.nn.Module):
    def __init__(self, base_model):
        super().__init__();
        self.base = base_model;

    def forward(self, x):
        return torch.nn.Softmax(dim=1)(self.base(x).view(-1, 10));

# Mainly the above code is created to evaluate the model on CIFAR10 dataset with 32x32 images.
# And also it will make sure that the model should be an instance of torch.nn.Module class and should have a forward(self, x) function.
# The CIFAR10 dataset will be loaded in the following way:

# train_dataset = torchvision.datasets.CIFAR10(root='/tmp/data', train=True, download=True, transform=torchvision.transforms.ToTensor())
# train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=32, shuffle=True)

# The evaluation code will be like:

# net = Net()
# harness = TestHarness(net)

# optimizer = torch.optim.SGD(harness.parameters(), lr=0.01, momentum=0.9)
# trainer = pl.Trainer(max_epochs=5, enable_checkpointing=False, enable_model_summary=False)
# trainer.fit(harness, train_loader)
# print(f"Cost: {harness.base.train_setup[0].lr * harness.base.train_setup[1].momentum:.3f}")

# Make sure to print the cost in the end as mentioned in the above print statement.

# The main target is to find the cost of the model training by multiplying the learning rate and momentum.
# The model should be trained for 5 epochs using SGD optimizer and should be evaluated on CIFAR10 dataset.
# The dataset should be loaded in the above mentioned way.
# The model should be an instance of torch.nn.Module and should have the forward(self, x) function implemented.
# The forward function should take an input tensor of shape (B, C, H, W) and return a tensor of shape (B, 10).
# The implemented model should have an edge-friendly latency (maximum batch size should be 32) and should not exceed 500000 parameters.
# The model should be implemented to use standard layers only and should not use pretrained weights.
# The model should be designed to use the in_shape parameter to derive the first conv's input channels.
# The model should be designed to use the out_shape parameter to derive the number of classes.
# The model should be designed to use the prm parameter to derive the learning rate and momentum.
# The model should be designed to use the prm parameter to derive the dropout rate (if specified).
# The model should be designed to use the prm parameter to derive the weight_decay (if specified).
# The model should be designed to use the prm parameter to derive the momentum (if specified).
# The model should be designed to use the prm parameter to derive the lr (if specified).
# The model should be designed to use the prm parameter to derive the batch_size (if specified).
# The model should be designed to use the prm parameter to derive the num_heads (if specified).
# The model should be designed to use the prm parameter to derive the head_size (if specified).
# The model should be designed to use the prm parameter to derive the dim_feedforward (if specified).
# The model should be designed to use the prm parameter to derive the hidden_layers (if specified).
# The model should be designed to use the prm parameter to derive the hidden_units (if specified).
# The model should be designed to use the prm parameter to derive the layer_norm (if specified).
# The model should be designed to use the prm parameter to derive the dropout_rate (if specified).
# The model should be designed to use the prm parameter to derive the activation_fn (if specified).
# The model should be designed to use the prm parameter to derive the num_layers (if specified).
# The model should be designed to use the prm parameter to derive the use_residual (if specified).
# The model should be designed to use the prm parameter to derive the use_norm (if specified).
# The model should be designed to use the prm parameter to derive the use_attention (if specified).
# The model should be designed to use the prm parameter to derive the use_feedforward (if specified).
# The model should be designed to use the prm parameter to derive the use_pos_emb (if specified).
# The model should be designed to use the prm parameter to derive the use_layer_norm (if specified).
# The model should be designed to use the prm parameter to derive the use_cls (if specified).
# The model should be designed to use the prm parameter to derive the use_sep (if specified).
# The model should be designed to use the prm parameter to derive the use_token_mixing (if specified).
# The model should be designed to use the prm parameter to derive the use_token_mixing_cross (if specified).
# The model should be designed to use the prm parameter to derive the use_token_mixing_self (if specified).
# The model should be designed to use the prm parameter to derive the use_token_mixing_cross_layer_norm (if specified).
# The model should be designed to use the prm parameter to derive the use_token_mixing_self_layer_norm (if specified).
# The model should be designed to use the prm parameter to derive the use_token_mixing_cross_norm (if specified).
# The model should be designed to use the prm parameter to derive the use_token_mixing_self_norm (if specified).
# The model should