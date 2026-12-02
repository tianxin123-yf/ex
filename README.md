实验五.CNN-卷积神经网络  田鑫 202410315035

一、实验目的
1. 理解卷积神经网络（CNN）的基本结构，掌握卷积层、池化层、全连接层的作用与计算流程。
2. 熟悉经典网络 LeNet-5 的模型结构，了解其在 MNIST 手写数字数据集上的分类原理。
3. 掌握使用 PyTorch 搭建卷积神经网络、数据集加载、模型训练、测试评估的完整流程。
4. 观察卷积层提取的特征图，理解卷积网络逐层提取特征的特点：底层提取边缘轮廓，高层提取抽象组合特征。
5. 掌握模型训练、测试阶段的区别，理解model.eval()、torch.no_grad()的作用，学会计算损失和分类准确率。

二、实验内容
1. 环境准备：安装 PyTorch、torchvision、matplotlib 库，加载 MNIST 手写数字数据集，划分训练集与测试集。
<img width="1596" height="784" alt="image" src="https://github.com/user-attachments/assets/958b3522-6b8e-4066-9321-8da9f1f802e4" />
2. 搭建 LeNet-5 网络：
   - 卷积层 1：Conv2d(1,6,5,padding=2)，Sigmoid 激活，2×2 平均池化
   - 卷积层 2：Conv2d(6,16,5)，Sigmoid 激活，2×2 平均池化
   - 全连接层：5×5×16→120→84→10，最后输出 10 个类别，对应数字 0~9
<img width="1416" height="1442" alt="image" src="https://github.com/user-attachments/assets/24bd8e40-8a1c-493d-ac51-ad299526ea10" />

3. 配置训练参数：使用交叉熵损失函数、Adam 优化器，设置迭代轮次 epoch，分批训练。
<img width="1500" height="652" alt="image" src="https://github.com/user-attachments/assets/eb3cf2de-fe81-4d55-b613-fb2d948a01fe" />

4. 训练流程：训练阶段开启梯度反向传播更新权重；测试阶段关闭梯度，计算测试集损失与准确率。
<img width="1572" height="686" alt="image" src="https://github.com/user-attachments/assets/4baf25ca-fc99-475c-85cb-4a5a4a111e88" />

5. 可视化：提取两层卷积后的特征图，对比原图、第一层特征、第二层特征，分析特征提取效果。
<img width="1472" height="1254" alt="image" src="https://github.com/user-attachments/assets/21484aa2-cd85-4a2a-8f11-49f3506609a7" />

6. 记录每轮 epoch 的测试损失、准确率，观察模型收敛变化趋势
<img width="1106" height="382" alt="image" src="https://github.com/user-attachments/assets/de3c222e-dba0-4b8d-9cb5-e370ec30a179" />
通过损失值曲线和准确率曲线图，也可以看出模型收敛良好，未出现明显过拟合，并且性能优秀。

三、实验结果与分析
1. 数值结果：随着训练轮数增加，测试集损失持续下降，分类准确率逐步上升并趋于稳定。训练 30 轮后，模型在 MNIST 测试集上准确率可达 97% 左右，说明 LeNet-5 能够较好完成手写数字识别任务。
   <img width="561" height="610" alt="image" src="https://github.com/user-attachments/assets/0566ee4d-2559-48de-be5b-83439f3d8976" />
   
   <img width="506" height="429" alt="image" src="https://github.com/user-attachments/assets/373d3607-062c-4562-a244-fcb1de54939c" />
2. 特征图可视化分析：
   第一层卷积（conv1）特征图：主要提取边缘、线条、轮廓等底层特征，还能大致看出数字外形。
     <img width="1200" height="200" alt="image" src="https://github.com/user-attachments/assets/0c13330c-2bfe-463e-a4e0-b4444d655483" />
     
   第二层卷积（conv2）特征图：特征更加抽象，是底层边缘组合后的高级特征，肉眼很难直接辨认原始数字，是网络学习到的语义信息。
     <img width="1200" height="600" alt="image" src="https://github.com/user-attachments/assets/172cf868-611c-43d4-bafc-6aee778283c9" />
     
   从可视化图像看到，第一层卷积层提取图像的基础低级特征，如边缘笔画等；第一次池化层的图像的尺寸被缩小为原来的一半，但主要结构仍被保留，噪声被有效抑制。在第二层卷积层中，特征图比第一层更加抽象，卷积核开始关注更高层次的组合结构，例如数字中的特定弯曲交叉形状；第二次池化进一步压缩空间维度。
虽然卷积和池化操作到最后的特征图对于人类来说无法分辨和解释，但是对于计算机和CNN算法来说，这样的卷积加池化使得网络能够专注于更加关键的判别特征。
总体来说，本次实验的模型不仅在指标上有不错的表现，通过可视化也能明显看到CNN从低层到高层逐步提取特征的过程。
3. 函数与模式分析：
    model.eval()：关闭 Dropout、BN 等训练专用层，固定模型权重，用于测试；torch.no_grad()关闭梯度计算，节省显存、加快运算。
    LeNet 使用 Sigmoid 激活函数，容易出现梯度消失，收敛速度相比 ReLU 更慢；采用平均池化，对特征整体信息保留更好。
4. 误差分析：模型仍存在少量识别错误，原因包括手写数字本身写法差异、网络结构简单、训练轮次、学习率等超参数影响。

四、实验总结与心得
本次实验复现了经典 LeNet-5 卷积神经网络，完整走完了深度学习分类任务从数据集加载、网络搭建、训练测试到结果可视化的全过程。我理解了卷积、池化、全连接层各自的功能，明白了卷积网络分层提取特征的核心思想。
实验中遇到缩进报错、维度不匹配等问题，认识到 Python 语法规范、张量维度检查在 PyTorch 编程里十分关键。同时区分了训练模式和测试模式，知道测试阶段不需要反向传播更新参数。
LeNet-5 作为早期 CNN，证明了卷积神经网络在图像识别上的优势，但 Sigmoid 激活、平均池化的设计存在局限。对比现代网络，我体会到后续 ReLU、最大池化等改进的意义。这次实验让我对卷积神经网络有了直观、具象的理解，为后续学习更深层的图像分类网络打下基础。
