import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=prm.get('weight_decay', 0.0)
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

# Generate a unique model with the following constraints:
#   - Total parameters <= 500000
#   - Edge-friendly latency (prefer simplicity over efficiency)
#   - Use standard PyTorch layers only
#   - Do not use pretrained weights
#   - Do not use GroupNorm; use BatchNorm2d only
#   - Use prm['lr'] and prm['momentum'] for optimizer
#   - Derive in_shape[1] to get channels (e.g., in_shape[1] for (3, 224, 224), in_shape[0] for 3)
#   - Refer to in_shape as (channels, height, width) (e.g., (3, 32, 32))
#   - Do NOT include the following blocks:
#     - GroupNorm (use BatchNorm2d only)
#     - Attention (e.g., PatchEmbed, Attention, WindowAttention)
#     - LayerNorm (use BatchNorm2d or GroupNorm)
#     - NCHWNorm (use BatchNorm2d or GroupNorm)
#   - Drop blocks like LayerNorm, NCHWNorm, or Attention (e.g., do NOT define or use:
#     - LayerNorm, NCHWNorm, Attention, PatchEmbed, WindowAttention
#     - GroupNorm (use BatchNorm2d only)
#   - Do NOT include any of the following helper blocks in your design:
#     - PatchEmbed, WindowAttention, NCHWNorm, GroupNorm, LayerNorm
#   - All blocks must be defined within this scope (do NOT import from external modules)
#   - The first (and only) required import in your design is:
#       import torch.nn as nn
#   - Return the complete Net class ONLY (no helper blocks, no other classes)
#   - Use prm['dropout'] to configure nn.Dropout (if you use it)
#   - The first layer MUST take in_shape[1] as the number of input channels (C)
#   - Use in_shape[1] to derive the number of channels after the first layer (e.g., 32, 64, 128)
#   - The final layer MUST have in_channels as its input (e.g., 64, 128, 256)
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer MUST NOT have more than num_classes units (do NOT use 'in_shape[0]')
#   - The final layer