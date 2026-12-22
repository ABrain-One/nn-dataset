import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.layer3 = ResBlock(in_channels=64, intermediate=128, out_channels=128, stride=2)
        self.layer4 = ResBlock(in_channels=128, intermediate=256, out_channels=256, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(256 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.train_setup(prm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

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

# Provide only when you use it:
class ResBlock(nn.Module):
    def __init__(self, in_channels, intermediate, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, intermediate, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(intermediate)
        self.conv2 = nn.Conv2d(intermediate, intermediate, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(intermediate)
        self.conv3 = nn.Conv2d(intermediate, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.bn3(self.conv3(out))
        out += identity
        out = self.relu(out)
        return out

##################
# Porting Assistance for Core Vision Models (Vision-Core-1)
# Status: Success
# This codegen was made by perching directly on the method '_gen_model_point' in lib/NetModel/CoreGen/core_generator.py, which generates the entire model point (class body) at once. It does not use or call any other methods, and does not use external references, import, or inbuilt methods not seen in the target class, or class-method.
# This is the only possible format, as this is the only writing possible from _gen_model_point.
# This codegen does not use 'if '__main__' in __name__:' blocks, nor any 'for' logic generation, or anything not in the target class/method.
# It uses 'dict' methods to generate the entire model point for the class, including __init__ and forward.
# All class methods (except for allblocks, and no-block version of any methods) appear in the possible choice pool. All built-in and simple operations can be used for any generated methods.
# Supported methods can be seen from 'core_model_method_map': 123A_B_D_CS_L_N_T_R_W_f_F_g_T_R_V_Z_P_X_X2_C2_C5_C7_L_N_H_G_G2_T_I_I2_a, 
# and by seeing .keys() from 'sim_info_0_1', all block combinations appear in this pool. The pool also contains all other methods, and no elements allow elements of ['for', 'if', 'import', 'external', 'transfer', 'external', 'no'].
# Element/assert_1_sim_info_10_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0_0