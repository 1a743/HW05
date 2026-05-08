import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import ssl
import time

# 解决MNIST数据集下载的SSL证书问题
ssl._create_default_https_context = ssl._create_unverified_context

# 超参数设置（与任务一保持一致，保证对比公平）
batch_size = 64
learning_rate = 0.001
num_epochs = 5
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 数据预处理与加载（与任务一完全相同）
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# 定义LeNet-5模型
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        # 卷积层C1 + 池化层S2
        self.c1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.s2 = nn.AvgPool2d(kernel_size=2, stride=2)
        # 卷积层C3 + 池化层S4
        self.c3 = nn.Conv2d(6, 16, kernel_size=5)
        self.s4 = nn.AvgPool2d(kernel_size=2, stride=2)
        # 卷积层C5
        self.c5 = nn.Conv2d(16, 120, kernel_size=5)
        # 全连接层F6 + 输出层
        self.f6 = nn.Linear(120, 84)
        self.out = nn.Linear(84, 10)
        # 激活函数
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.sigmoid(self.s2(self.c1(x)))
        x = self.sigmoid(self.s4(self.c3(x)))
        x = self.sigmoid(self.c5(x))
        x = x.view(-1, 120)  # 展平特征图
        x = self.sigmoid(self.f6(x))
        x = self.out(x)
        return x

# 初始化模型、损失函数和优化器
model = LeNet5().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 训练模型
print("开始训练LeNet-5...")
start_time = time.time()
total_step = len(train_loader)
for epoch in range(num_epochs):
    for i, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播与优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i+1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{total_step}], Loss: {loss.item():.4f}')

# 记录训练耗时
train_time = time.time() - start_time
print(f"\n训练完成，总耗时: {train_time:.2f} 秒")

# 测试模型
print("\n开始测试LeNet-5...")
model.eval()
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f'LeNet-5 测试集准确率: {accuracy:.2f} %')