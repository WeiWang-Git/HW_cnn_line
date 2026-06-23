# 这是一个手写数字识别的程序，使用了PyTorch和Pygame库。程序首先加载MNIST数据集，训练一个卷积神经网络模型，然后通过Pygame提供的绘图界面让用户手写数字，并将手写的数字图像传入训练好的模型进行识别，最后输出识别结果。
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from PIL import Image
from matplotlib import pyplot as plt  # 导入matplotlib库中的pyplot模块，用于绘制图像
import torchvision.transforms as transforms
import pygame
from pygame.locals import QUIT, MOUSEBUTTONDOWN, MOUSEMOTION, MOUSEBUTTONUP, KEYDOWN, K_RETURN
import sys
sys.setrecursionlimit(sys.getrecursionlimit() * 5)

# 创建一个MNIST数据集的实例
# 创建一个MNIST数据集的实例，其中包括训练图像和标签
training_data = datasets.MNIST(
    root="data",  # 下载的跟目录
    train=True,  # 加载训练数据集
    download=True,  # 如果数据集不存在，将自动下载
    transform=ToTensor()  # 将图像数据转换为Tensor格式的数据（张量），pytorch使用tensor数据流所以这里要转换
)

test_data = datasets.MNIST(
    root="data",  # 下载的跟目录
    train=False,  # 加载测试数据集
    download=True,  # 如果数据集不存在，将自动下载
    transform=ToTensor()  # 将图像数据转换为Tensor格式的数据（张量），pytorch使用tensor数据流所以这里要转换
)

figure = plt.figure()  # 创建一个新的图像画布
for i in range(12):  # 遍历前12张图片0-12
    img, label = training_data[i]
    figure.add_subplot(3, 4, i+1)
    plt.title(label)
    plt.axis("off")
    # 使用imshow函数显示图像，其中img.squeeze()将图像的通道维度去除，cmap="gray"表示使用灰度颜色映射
    plt.imshow(img.squeeze(), cmap="gray")
plt.show()
# 创建一个神经网络模型


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()  # 将图像展平
        self.hidden1 = nn.Linear(28*28, 128)  # 第一个隐藏层，输入维度为28*28，输出维度为128
        self.hidden2 = nn.Linear(128, 256)    # 第二个隐藏层，输入维度为128，输出维度为256
        self.out = nn.Linear(256, 10)         # 输出层，输入维度为256，输出维度为10（对应10个数字类别）

    def forward(self, x):
        x = self.flatten(x)        # 将输入图像展平
        x = self.hidden1(x)        # 第一个隐藏层的线性变换
        x = torch.relu(x)          # 使用relu激活函数
        x = self.hidden2(x)        # 第二个隐藏层的线性变换
        x = torch.relu(x)          # 使用relu激活函数
        x = self.out(x)            # 输出层的线性变换（未经激活函数）

        return x                   # 返回模型的输出


# 训练模型和测试模型的函数


def train(dataloader, model, loss_fn, optimizer):
    model.train()
    batch_size_num = 1
    for X, y in dataloader:  # 其中batch为每一个数据的编号
        X, y = X.to(device), y.to(device)  # 把训练数据集和标签传入cpu或GPU
        pred = model.forward(X)  # 自动初始化 w权值
        loss = loss_fn(pred, y)  # 通过交叉熵损失函数计算损失值loss
        # Backpropagation 进来一个batch的数据，计算一次梯度，更新一次网络
        optimizer.zero_grad()  # 梯度值清零
        loss.backward()  # 反向传播计算得到每个参数的梯度值
        optimizer.step()  # 根据梯度更新网络参数

        loss = loss.item()  # 获取损失值
        print(f"loss: {loss:>7f}  [number:{batch_size_num}]")
        batch_size_num += 1


def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()  # 梯度管理
    test_loss, correct = 0, 0
    with torch.no_grad():  # 一个上下文管理器，关闭梯度计算。当你确认不会调用Tensor.backward()的时候。这可以减少计算所用内存消耗。
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model.forward(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
            # dim=1表示每一行中的最大值对应的索引号，dim=0表示每一列中的最大值对应的索引号
            a = (pred.argmax(1) == y)
            b = (pred.argmax(1) == y).type(torch.float)
    test_loss /= num_batches  # 计算正确率
    correct /= size  # 计算损失
    print(f"Test result: \n Accuracy: {(100*correct)}%, Avg loss: {test_loss}")


# 检查是否支持CUDA，然后选择设备
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

# 创建数据加载器
# 创建一个训练数据加载器，将training_data（训练数据集）分成64张图像一组的批次
train_dataloader = DataLoader(training_data, batch_size=64)
# 创建一个测试数据加载器，将test_data（测试数据集）分成64张图像一组的批次。
test_dataloader = DataLoader(test_data, batch_size=64)

# 创建模型并传入设备
model = NeuralNetwork().to(device)

# 多分类使用交叉熵损失函数
loss_fn = nn.CrossEntropyLoss()  # 创建交叉熵损失函数对象，因为手写字识别中一共有10个数字，输出会有10个结果
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # 创建一个优化器
# params：要训练的参数，一般我们传入的都是model.parameters()。
# lr：learning_rate学习率，也就是步长。

# 训练模型
for epoch in range(2):  # 训练次数
    print(f"Epoch {epoch + 1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    test(test_dataloader, model, loss_fn)


# 识别手写数字
def get_handwritten_input():
    pygame.init()

    # 设置窗口
    window = pygame.display.set_mode((280, 280))
    pygame.display.set_caption('Handwritten Input')
    window.fill((0, 0, 0))  # 设置背景为黑色

    drawing = False
    last_pos = None

    while True:
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == MOUSEBUTTONDOWN:
                drawing = True
            elif event.type == MOUSEMOTION:
                if drawing:
                    mouse_x, mouse_y = pygame.mouse.get_pos()
                    if last_pos:
                        pygame.draw.line(
                            window, (255, 255, 255), last_pos, (mouse_x, mouse_y), 12)  # 设置绘画颜色为白色
                    last_pos = (mouse_x, mouse_y)
            elif event.type == MOUSEBUTTONUP:
                drawing = False
                last_pos = None
            pygame.display.update()
            if event.type == KEYDOWN and event.key == K_RETURN:
                pygame.image.save(window, 'handwritten_input.png')
                return 'handwritten_input.png'

# 定义一个函数来识别手写数字


def recognize_handwritten_digit(image_path, model):
    image = Image.open(image_path).convert('L')

    preprocess = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
    ])
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0)
    input_batch = input_batch.to(device)

    with torch.no_grad():
        output = model(input_batch)

    _, predicted_class = torch.max(output, 1)

    return predicted_class.item()


def main():
    while True:  # 死循环保证程序一直运行，直到关闭
        image_path = get_handwritten_input()
        predicted_digit = recognize_handwritten_digit(image_path, model)
        print(f"The predicted digit is: {predicted_digit}")


if __name__ == "__main__":
    main()
