# 1、导入环境的包
import os
import csv
import tensorflow as tf
import random #随机数生成
import numpy as np #数据处理
import pandas as pd #数据处理
import matplotlib.pyplot as plt #画图工具
import matplotlib as mpl
from datetime import datetime

#keras相关包
from keras.models import Sequential
from keras.models import load_model
from keras.layers import Dense, Flatten, RepeatVector
from keras.layers import Conv1D, MaxPooling1D, Conv2D, MaxPooling2D
from keras.layers import LSTM,GRU,Reshape
from keras.layers import Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint,ReduceLROnPlateau

mpl.rcParams['font.family'] = 'SimHei' #画图显示中文，不乱码
plt.rcParams['axes.unicode_minus'] = False   # 步骤二（解决坐标轴负数的负号显示问题）
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

# 2、固定随机数，方便复现
def setup_seed(seed):
    random.seed(seed)  # 为python设置随机种子
    np.random.seed(seed)  # 为numpy设置随机种子
    tf.random.set_seed(seed)  # tf cpu fix seed
    os.environ['TF_DETERMINISTIC_OPS'] = '1'  # tf gpu fix seed, please `pip install tensorflow-determinism` first

setup_seed(21)

# GPU配置：优先使用第一张GPU，并开启显存按需增长
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.set_visible_devices(gpus[0], 'GPU')
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print('使用GPU设备：', gpus[0])
    except RuntimeError as e:
        print('GPU配置失败：', e)
else:
    print('未检测到GPU，使用CPU运行。')

#3、读入数据
path = r'E:\毕设\数据.csv'#路径可改变，导入数据为excel数据，也可为txt数据，可直接替换数据进行实验
OUTPUT_BASE_DIR = os.path.join(os.path.dirname(path), 'outputs')
RUN_OUTPUT_DIR = os.path.join(OUTPUT_BASE_DIR, datetime.now().strftime('%Y%m%d_%H%M%S'))
MODEL_DIR = os.path.join(RUN_OUTPUT_DIR, 'model')
LOSS_DIR = os.path.join(RUN_OUTPUT_DIR, 'data_loss')
PREDICT_DIR = os.path.join(RUN_OUTPUT_DIR, 'data_predict')
FIGURE_DIR = os.path.join(RUN_OUTPUT_DIR, 'figures')
for folder in [RUN_OUTPUT_DIR, MODEL_DIR, LOSS_DIR, PREDICT_DIR, FIGURE_DIR]:
    os.makedirs(folder, exist_ok=True)
print('输出目录：', RUN_OUTPUT_DIR)
df1=pd.read_csv(path,encoding='gbk')#使用'gbk'编码格式读入数据
# df1 = df1.iloc[:,1:]#第一列为时间，取之后的特征列
print(df1.shape)

#4、缺失值“nan”处理
def my_fillnan(df):
    ## 找到所有还有nan缺失值的列:
    droping_list_all = []
    data_columns = len(df.columns)
    for j in range(0, data_columns):
        if not df.iloc[:, j].notnull().all():
            droping_list_all.append(j)
            # print(df.iloc[:,j].unique())
    print(droping_list_all)
    ## 去掉缺失值
    for j in range(0, data_columns):
        df.iloc[:, j] = df.iloc[:, j].fillna(df.iloc[:, j].mean())
    ## 再做一次精神检查，确保没有nan
    df.isnull().sum()
    return df

df1 = my_fillnan(df1)

#5、数据归一化（保持MinMax，确保数值稳定）
# 核心优化：加长训练轮数 + 放宽EarlyStopping + 梯度裁剪
def guiyihua1(df1):
    df1 = np.array(df1) # 转为numpy格式，方便数据处理
    df = df1[:,1:df1.shape[1]] # 取时间列之外的所有列数据进行归一化
    df_Max = []
    df_Min = []
    df_columns = df.shape[1]#取不含时间轴矩阵的列数
    for i in range(0, df_columns):
        df_Max.append(max(df[:,i]))#取每一列的最大值
        df_Min.append(min(df[:,i]))#取每一列的最小值
    df_Max = np.array(df_Max)
    df_Min = np.array(df_Min)
    for i in range(0, df_columns):
        df1[:,i+1] = (df1[:,i+1] - df_Min[i]) / (df_Max[i] - df_Min[i])#此时矩阵df1中含有时间轴，并且除时间轴之前的数据均归一化完成

    return df1,df_Max,df_Min

df,df_Max,df_Min=guiyihua1(df1) #后面反归一化需要用到df_Max,df_Min
# print(df.shape)
# print(df_Max)
# print(df_Min)

# #6、划分训练集和测试集
ratio=0.9

datatrain = df[0:int(len(df) * ratio)] #90%数据作为训练集
datatest  = df[int(len(df) * ratio):len(df)] #10%数据作为测试集



#7、给数据打标签，转为可监督数据
def create_dataset(data,time_step):#flag为预测第几列的数据，B为Batch_Size
    print('data processing...')
    X = []
    Y = []
    time = data[:, 0] # 取第一列的数据判断分割三组风速的数据
    lenth = data.shape[0] - time_step
    i=0
    time_final = []
    while i < lenth:
        if i + time_step < lenth and time[i + time_step] < time[i]:  # 此处不能是i+time_step+1，如果是则没取到最后一个数
            i = i + time_step  # 很关键，只有在轨迹交接的时候才会用到，故不会对下面的计算产生影响
        x = []
        y = []
        for j in range(i, i + time_step):
            xi = []
            for k in range(1, data.shape[1]):
                xi.append(data[j,k]) # 将每一行的15列元素加入xi中
            x.append(xi) # 将每一列，时间步10行的元素加入x
        for l in range(1, data.shape[1]):
            y.append(data[i+time_step,l])
        time_final.append(time[i + time_step])
        X.append(x) # X的形状是num * 10 * 15，num = data.shape[0](数据行数)-time_step(10)
        Y.append(y) # X的形状是num * 10 * 1
        i = i + 1 # 计数，暂时没用
    return np.array(X),np.array(Y),time_final

time_step=10 # 时间步，比如用数据1~10去预测第11个数据
train_x,train_y,time_train=create_dataset(datatrain,time_step)
test_x,test_y,time_test=create_dataset(datatest,time_step)
# 注意shape[0]为个数，shape[1]为时间步，shape[2]为特征数,此单输入单输出模型shape[2]应为1，即一个特征
print('训练集x的shape:',train_x.shape,'训练集y的shape:',train_y.shape)
print('测试集x的shape:',test_x.shape,'测集y的shape:',test_y.shape)

fig_cnt = 1
#8、使用API定义模型
class model_train:
    def __init__(self,train_x,train_y,test_x,test_y,fig_cnt,epoch = 1000,batch = 256):
        self.train_x = train_x # 训练集 输入x
        self.train_y = train_y # 训练集 标签y
        self.test_x = test_x # 测试集 输入x
        self.test_y = test_y # 测试集 标签y
        self.fig_cnt = fig_cnt # 当前图片的序号
        self.epoch = epoch # 训练轮次
        self.batch = batch # 训练多少组计算一次loss
        # 使用 tf.data 预取，减少输入流水线瓶颈，提高 GPU 利用率
        self.train_ds = tf.data.Dataset.from_tensor_slices((self.train_x, self.train_y)).batch(self.batch).prefetch(tf.data.AUTOTUNE)
        self.test_ds = tf.data.Dataset.from_tensor_slices((self.test_x, self.test_y)).batch(self.batch).prefetch(tf.data.AUTOTUNE)


    ##A、网络结构CNN-LSTM
    def model_train_cnnlstm(self,model):
        model.add(Conv1D(filters=32,kernel_size=1, padding='same', strides=1, activation='relu',input_shape=(self.train_x.shape[1], self.train_x.shape[2]))) # 采用1dcnn，输入尺寸是10*15
        model.add(MaxPooling1D(pool_size=1)) # 最大池化层，池化尺寸为1
        model.add(Conv1D(filters=32,kernel_size=1, padding='same', strides=1, activation='relu')) # 采用1dcnn，卷积通道数32，卷积和尺寸1，padding方式为same，补偿为1，激活函数为rule函数
        model.add(MaxPooling1D(pool_size=1)) # 最大池化层，池化尺寸为1
        model.add(Flatten())  # 展平层
        model.add(RepeatVector(1)) # 给数据增加维度之前是n，现在是n*30,降低RepeatVector(10)系数可能提高精度
        model.add(LSTM(50,return_sequences=True, recurrent_dropout=0.1)) # LSTM层，禁用cuDNN专用路径以兼容DirectML
        model.add(Dropout(0.4)) # 降低过拟合，更强正则化缓解过拟合
        model.add(LSTM(50,return_sequences=False, recurrent_dropout=0.1)) # LSTM层，禁用cuDNN专用路径以兼容DirectML
        model.add(Dropout(0.4)) # 降低过拟合，更强正则化缓解过拟合
        model.add(Dense(15,activation='linear')) #全连接层，神经元29，输出为1行29列
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0)) # 设置损失函数为mse，优化器选择adam，梯度裁剪防止梯度爆炸
        # 输出模型的概要信息
        model.summary()
        # fit network
        checkpoint_path = os.path.join(MODEL_DIR, 'cnnlstm_best_model.keras')  # 模型保存路径
        keras_callbacks = [ModelCheckpoint(checkpoint_path, monitor='val_loss', verbose=2, save_best_only=True, mode='min',
                            save_weights_only=False)]  # 回调函数，当val_loss最小时，保存模型在上面的路径中
        myReduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=600, verbose=2, mode='min',
                                        epsilon=0.0001,
                                        cooldown=0,
                                        min_lr=0.000001)  # 当patience轮模型没有优化（val_loss没有降低），学习率learning = learning*factor，且最低只降到min_lr
        history = model.fit(self.train_ds, epochs=self.epoch,
                            validation_data=self.test_ds, verbose=2, shuffle=False,
                            callbacks=[keras_callbacks,myReduce_lr])
        # fit函数参数备注，只在这里注释了，下面的道理一样
        # a、epochs为训练轮数
        # b、batch_size为块数，比如刚开始先训练第1~5组数据，训练完成之后再训练6~10组数据，可用于减少内存消耗，提高训练速度
        # c、validation_data用来在每个epoch或者每几个epoch之后，验证一次验证集，用来及早发现问题，比如过拟合，或者超参数设置有问题。
        #   这样可以方便我们及时调整参数
        # d、verbose：日志显示
        #   verbose = 0 为不在标准输出流输出日志信息
        #   verbose = 1 为输出进度条记录
        #   verbose = 2 为每个epoch输出一行记录
        # e、shuffle是否打乱数据，此次为false即不打乱，按顺序训练

        model.summary() # 打印模型参数
        return model,history

    ##B、网络结构CNN
    def model_train_cnngru(self,model):
        model.add(Conv1D(filters=32,kernel_size=1, padding='same', strides=1, activation='relu',input_shape=(self.train_x.shape[1], self.train_x.shape[2]))) # 采用1dcnn，输入尺寸是10*15
        model.add(MaxPooling1D(pool_size=1)) # 最大池化层，池化尺寸为1
        model.add(Conv1D(filters=32,kernel_size=1, padding='same', strides=1, activation='relu')) # 采用1dcnn，卷积通道数32，卷积和尺寸1，padding方式为same，补偿为1，激活函数为rule函数
        model.add(MaxPooling1D(pool_size=1)) # 最大池化层，池化尺寸为1
        model.add(Flatten()) # 展平层
        # model.add(RepeatVector(1))
        model.add(Dense(100, activation='relu')) # 全连接层，神经元100
        model.add(Dropout(0.4)) # 降低过拟合，更强正则化缓解过拟合
        model.add(Dense(15,activation='relu')) #全连接层，神经元29，输出为1行29列
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0)) # 设置损失函数为mse，优化器选择adam，梯度裁剪防止梯度爆炸
        # fit network
        checkpoint_path = os.path.join(MODEL_DIR, 'cnn_best_model.keras')  # 模型保存路径
        keras_callbacks = [ModelCheckpoint(checkpoint_path, monitor='val_loss', verbose=2, save_best_only=True, mode='min',
                            save_weights_only=False)]  # 回调函数，当val_loss最小时，保存模型在上面的路径中
        myReduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=200, verbose=2, mode='min',
                                        epsilon=0.0001,
                                        cooldown=0,
                                        min_lr=0.000001)  # 当patience轮模型没有优化（val_loss没有降低），学习率learning = learning*factor，且最低只降到min_lr
        history = model.fit(self.train_ds, epochs=self.epoch,
                            validation_data=self.test_ds, verbose=2, shuffle=False,
                            callbacks=[keras_callbacks,myReduce_lr])
        model.summary() # 打印模型参数
        return model,history

    ##C、网络结构BP
    def model_train_bp(self,model):
        model.add(Flatten()) # 展平层
        model.add(Dense(50,activation='relu')) # 全连接层，神经元数50，激活函数‘rule’
        model.add(Dropout(0.4)) # 降低过拟合，更强正则化缓解过拟合
        model.add(Dense(50,activation='relu')) # 全连接层，神经元数50，激活函数‘rule’
        model.add(Dropout(0.4)) # 降低过拟合，更强正则化缓解过拟合
        model.add(Dense(15,activation='relu')) #全连接层，神经元29，输出为1行29列
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0)) # 设置损失函数为mse，优化器选择adam，梯度裁剪防止梯度爆炸
        # fit network
        checkpoint_path = os.path.join(MODEL_DIR, 'bp_best_model.keras')  # 模型保存路径
        keras_callbacks = [ModelCheckpoint(checkpoint_path, monitor='val_loss', verbose=2, save_best_only=True, mode='min',
                            save_weights_only=False)]  # 回调函数，当val_loss最小时，保存模型在上面的路径中
        myReduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=200, verbose=2, mode='min',
                                        epsilon=0.0001,
                                        cooldown=0,
                                        min_lr=0.000001)  # 当patience轮模型没有优化（val_loss没有降低），学习率learning = learning*factor，且最低只降到min_lr
        history = model.fit(self.train_ds, epochs=self.epoch,
                            validation_data=self.test_ds, verbose=2, shuffle=False,
                            callbacks=[keras_callbacks,myReduce_lr])
        model.summary() # 打印模型参数
        return model, history

    ##D、网络结构LSTM
    def model_train_lstm(self,model):
        model.add(LSTM(50, return_sequences=True, recurrent_dropout=0.1,input_shape=(self.train_x.shape[1], self.train_x.shape[2]))) # LSTM层，禁用cuDNN专用路径以兼容DirectML
        model.add(Dropout(0.4)) # 降低过拟合，更强正则化缓解过拟合
        model.add(LSTM(50,return_sequences=False, recurrent_dropout=0.1)) # LSTM层，禁用cuDNN专用路径以兼容DirectML
        model.add(Dropout(0.4)) # 降低过拟合，更强正则化缓解过拟合
        model.add(Dense(15,activation='relu')) #全连接层，神经元29，输出为1行29列
        model.compile(loss='mse', optimizer=Adam(clipnorm=1.0)) # 设置损失函数为mse，优化器选择adam，梯度裁剪防止梯度爆炸
        # fit network
        checkpoint_path = os.path.join(MODEL_DIR, 'lstm_best_model.keras')  # 模型保存路径
        keras_callbacks = [ModelCheckpoint(checkpoint_path, monitor='val_loss', verbose=2, save_best_only=True, mode='min',
                            save_weights_only=False)]  # 回调函数，当val_loss最小时，保存模型在上面的路径中
        myReduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=200, verbose=2, mode='min',
                                        epsilon=0.0001,
                                        cooldown=0,
                                        min_lr=0.000001)  # 当patience轮模型没有优化（val_loss没有降低），学习率learning = learning*factor，且最低只降到min_lr
        history = model.fit(self.train_ds, epochs=self.epoch,
                            validation_data=self.test_ds, verbose=2, shuffle=False,
                            callbacks=[keras_callbacks,myReduce_lr])
        model.summary() # 打印模型参数
        return model, history

    ##E、网络结构GRU
    def model_train_gru(self,model):
        model.add(GRU(50, return_sequences=True, recurrent_dropout=0.1,input_shape=(self.train_x.shape[1], self.train_x.shape[2]))) # GRU层，禁用cuDNN专用路径以兼容DirectML
        model.add(Dropout(0.4)) # 降低过拟合，更强正则化缓解过拟合
        model.add(GRU(50,return_sequences=False, recurrent_dropout=0.1)) # GRU层，禁用cuDNN专用路径以兼容DirectML
        model.add(Dropout(0.4)) # 降低过拟合，更强正则化缓解过拟合
        model.add(Dense(15,activation='relu')) #全连接层，神经元29，输出为1行29列
        model.compile(loss='mse', optimizer='adam')#设置损失函数为mse，优化器选择adam
        # fit network
        checkpoint_path = os.path.join(MODEL_DIR, 'gru_best_model.keras')  # 模型保存路径
        keras_callbacks = [ModelCheckpoint(checkpoint_path, monitor='val_loss', verbose=2, save_best_only=True, mode='min',
                            save_weights_only=False)]  # 回调函数，当val_loss最小时，保存模型在上面的路径中
        myReduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=200, verbose=2, mode='min',
                                        epsilon=0.0001,
                                        cooldown=0,
                                        min_lr=0.000001)  # 当patience轮模型没有优化（val_loss没有降低），学习率learning = learning*factor，且最低只降到min_lr
        history = model.fit(self.train_ds, epochs=self.epoch,
                            validation_data=self.test_ds, verbose=2, shuffle=False,
                            callbacks=[keras_callbacks,myReduce_lr])
        model.summary() # 打印模型参数
        return model, history

    def network_train(self,flag):
        model = Sequential()
        if flag == 'cnnlstm':
            model,history = self.model_train_cnnlstm(model)
            self.my_save(model,history,flag)
            print(flag+"模型训练完毕！！")
        elif flag == 'cnn':
            model,history = self.model_train_cnngru(model)
            self.my_save(model, history, flag)
            print(flag + "模型训练完毕！！")
        elif flag == 'bp':
            model, history = self.model_train_bp(model)
            self.my_save(model, history, flag)
            print(flag + "模型训练完毕！！")
        elif flag == 'lstm':
            model, history = self.model_train_lstm(model)
            self.my_save(model, history, flag)
            print(flag + "模型训练完毕！！")
        elif flag == 'gru':
            model, history = self.model_train_gru(model)
            self.my_save(model, history, flag)
            print(flag + "模型训练完毕！！")
        else:
            print("发生异常：训练模型未知，非已有模型，请重新赋值flag")
        return self.fig_cnt

    def my_save(self,model, history, model_name):
        model.save(os.path.join(MODEL_DIR, model_name + '_model.keras'))#保存模型
        data_loss = pd.DataFrame(history.history['loss'])  #
        # mode='a'表示追加, index=True表示给每行数据加索引序号, header=False表示不加标题
        data_loss.to_csv(os.path.join(LOSS_DIR, "loss_" + model_name + ".csv"), mode='w', index=False, header=['loss_' + model_name])#保存损失
        plt.figure(self.fig_cnt)
        plt.plot(history.history['loss'])
        plt.plot(history.history['val_loss'])
        plt.title(model_name+'Model Loss')
        plt.ylabel('loss')
        plt.xlabel('epoch')
        plt.legend(['train','test'], loc='upper right')  # 图例显示的位置在右上
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURE_DIR, model_name + '_loss.png'), dpi=300)
        self.fig_cnt += 1

#9、训练网络，取消对应的注释即可
mt =model_train(train_x,train_y,test_x,test_y,fig_cnt,epoch = 3000,batch = 256)
fig_cnt = mt.network_train(flag='cnnlstm') # cnnlstm模型训练
fig_cnt = mt.network_train(flag='cnn') # cnn模型训练
fig_cnt = mt.network_train(flag='bp') # bp模型训练
fig_cnt = mt.network_train(flag='lstm') # lstm模型训练
fig_cnt = mt.network_train(flag='gru') # gru模型训练



#10、训练集和测试集分别验证
#10.1导入模型
from keras.models import load_model
model_cnnlstm = load_model(os.path.join(MODEL_DIR, 'cnnlstm_model.keras')) # 导入模型cnnlstm
model_cnn = load_model(os.path.join(MODEL_DIR, 'cnn_model.keras')) # 导入模型cnn
model_bp = load_model(os.path.join(MODEL_DIR, 'bp_model.keras')) # 导入模型bp
model_lstm = load_model(os.path.join(MODEL_DIR, 'lstm_model.keras')) # 导入模型lstm
model_gru = load_model(os.path.join(MODEL_DIR, 'gru_model.keras')) # 导入模型gru

# model_cnnlstm.summary()
# model_cnn.summary()
# model_bp.summary()
# model_lstm.summary()
# model_gru.summary()

##10.2模型优化
def model_optimize(model,model_name,learning,epoch):
    print('*****当前是模型：'+model_name+'在优化*****')
    checkpoint_path = os.path.join(MODEL_DIR, model_name + '_model1.keras') # 模型保存路径
    keras_callbacks =[ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, mode='min')] #回调函数，选择val_loss最低的模型保存
    adam = Adam(learning_rate=learning) # 设置学习率
    model.compile(loss='mse', optimizer=Adam(clipnorm=1.0))#设置损失函数为mse，优化器选择adam，梯度裁剪
    model.fit(train_x, train_y, epochs=epoch, batch_size=50, validation_data=(test_x, test_y), verbose=2, shuffle=False,callbacks = keras_callbacks)

##优化网路，取消对应的注释即可，这次没用到
# model_optimize(model_cnnlstm,'cnnlstm',0.01,200)
# model_optimize(model_cnn,'cnn',0.02,20)
# model_optimize(model_bp,'bp',0.0001,200)
# model_optimize(model_lstm,'lstm',0.001,100)
# model_optimize(model_gru,'gru',0.001,100)

#10.3预测验证
##此处模型选择有两种方式，a、可以选择上面实时训练的模型，b、也可以导入训练好的模型
def reverse_test_y(test_y,model_name,max,min,flag):
    for i in range(test_y.shape[1]):
        test_y[:,i] = test_y[:,i] * (max[i] - min[i]) + min[i]#反归一化

        #将数据保存到csv文件中
    mesure_y = pd.DataFrame(test_y)  #
    if flag == 0:
        mesure_y.insert(0, "time", time_train, allow_duplicates=False)
    else:
        mesure_y.insert(0, "time", time_test, allow_duplicates=False)
    # mode='a'表示追加, index=True表示给每行数据加索引序号, header=False表示不加标题
    mesure_y.to_csv(os.path.join(PREDICT_DIR, 'mesure_' + model_name + '.csv'), mode='w',
                      index=False)  # , header=['predt_' + model_name]
    return test_y

def predict_and_reverse(model,model_name,x,max,min,flag):
    y_predt = model.predict(x) # 预测轨迹

    for i in range(y_predt.shape[1]):
        y_predt[:,i] = y_predt[:,i] * (max[i] - min[i]) + min[i] # 反归一化

        # 将数据保存到csv文件中
    data_predt = pd.DataFrame(y_predt)  #
    if flag == 0:
        data_predt.insert(0, "time", time_train, allow_duplicates=False)
    else:
        data_predt.insert(0, "time", time_test, allow_duplicates=False)
    # mode='a'表示追加, index=True表示给每行数据加索引序号, header=False表示不加标题
    data_predt.to_csv(os.path.join(PREDICT_DIR, 'predt_'+model_name+'.csv'), mode='w', index=False) # , header=['predt_' + model_name] 加上这个是标题
    return y_predt

#11、评价指标计算
def Calculate_MAE(predict,true,flag):

    print('*****************************训练模型'+flag+'评价指标******************************')

    sum = 0
    for i in range(predict.shape[0]):
        for j in range(predict.shape[1]):
            sum += abs(predict[i,j]-true[i,j])
    mae = sum/(predict.shape[0]* predict.shape[1]) # 1、平均绝对误差

    sum = 0
    for i in range(predict.shape[0]):
        for j in range(predict.shape[1]):
            sum += (predict[i,j]-true[i,j])*(predict[i,j]-true[i,j])
    mse = sum/(predict.shape[0]* predict.shape[1]) # 2、均方误差

    rmse = np.sqrt(mse)                            # 3、均方根误差

    sum = 0
    cnt = 0
    for i in range(predict.shape[0]):
        for j in range(predict.shape[1]):
            if(true[i,j] != 0):
                sum += abs((true[i,j]-predict[i,j])/predict[i,j])
                cnt += 1
    mape = sum*100/cnt                             # 4、平均绝对百分比误差

    sum_fenzi = 0
    for i in range(predict.shape[0]):
        for j in range(predict.shape[1]):
            sum_fenzi += (predict[i,j]-true[i,j])*(predict[i,j]-true[i,j])
    sum_temp = 0
    cnt = 0
    for i in range(predict.shape[0]):
        for j in range(predict.shape[1]):
            sum_temp += true[i,j]
            cnt += 1
    sum_fenmu = 0
    for i in range(predict.shape[0]):
        for j in range(predict.shape[1]):
            sum_fenmu += (true[i,j]-sum_temp/cnt)*(true[i,j]-sum_temp/cnt)
    R2 = 1 - sum_fenzi/sum_fenmu                   # 5、（R-Square）决定系数，【0,1】之间，越接近1越好，拟合效果越好
    print(flag + '模型-MAE:',  mae) # 平均绝对误差
    print(flag + '模型-MSE:',  mse)  # 均方误差
    print(flag + '模型-RMSE:', rmse)  # 均方根误差
    print(flag + '模型-MAPE:', mape)  # 平均绝对百分比误差
    print(flag + '模型-R2:',   R2)  #  （R-Square）决定系数
    return mae,mse,rmse,mape,R2

test_y = reverse_test_y(test_y,'test',df_Max,df_Min,flag=1)
test_y_predt_cnnlstm=predict_and_reverse(model_cnnlstm,'cnnlstm_test',test_x,df_Max,df_Min,flag=1) # 预测+反归一化-cnnlstm模型
test_y_predt_cnn=predict_and_reverse(model_cnn,'cnn_test',test_x,df_Max,df_Min,flag=1) # 预测+反归一化-cnn模型
test_y_predt_bp=predict_and_reverse(model_bp,'bp_test',test_x,df_Max,df_Min,flag=1) # 预测+反归一化-bp模型
test_y_predt_lstm=predict_and_reverse(model_lstm,'lstm_test',test_x,df_Max,df_Min,flag=1) # 预测+反归一化-lstm模型
test_y_predt_gru=predict_and_reverse(model_gru,'gru_test',test_x,df_Max,df_Min,flag=1) # 预测+反归一化-gru模型

train_y = reverse_test_y(train_y,'train',df_Max,df_Min,flag=0)
train_y_predt_cnnlstm=predict_and_reverse(model_cnnlstm,'cnnlstm_train',train_x,df_Max,df_Min,flag=0) # 评价指标计算-cnnlstm模型
train_y_predt_cnn=predict_and_reverse(model_cnn,'cnn_train',train_x,df_Max,df_Min,flag=0) # 评价指标计算-cnn模型
train_y_predt_bp=predict_and_reverse(model_bp,'bp_train',train_x,df_Max,df_Min,flag=0) # 评价指标计算-bp模型
train_y_predt_lstm=predict_and_reverse(model_lstm,'lstm_train',train_x,df_Max,df_Min,flag=0) # 评价指标计算-lstm模型
train_y_predt_gru=predict_and_reverse(model_gru,'gru_train',train_x,df_Max,df_Min,flag=0) # 评价指标计算-gru模型

print('-----------------------------------------------------------------------------')
print('********************************测试集预测-评价指标*****************************')
print(test_y.shape) # 打印test_y的数据形状
Calculate_MAE(test_y_predt_cnnlstm,test_y,'cnnlstm') # 计算cnnlstm模型预测测试集的评价指标
Calculate_MAE(test_y_predt_cnn,test_y,'cnn') # 计算cnn模型预测测试集的评价指标
Calculate_MAE(test_y_predt_bp,test_y,'bp') # 计算bp模型预测测试集的评价指标
Calculate_MAE(test_y_predt_lstm,test_y,'lstm') # 计算lstm模型预测测试集的评价指标
Calculate_MAE(test_y_predt_gru,test_y,'gru') # 计算gru模型预测测试集的评价指标

print('-----------------------------------------------------------------------------')
print('********************************训练集预测-评价指标*****************************')
print(train_y.shape) # 打印train_y的数据形状
Calculate_MAE(train_y_predt_cnnlstm,train_y,'cnnlstm') # 计算cnnlstm模型预测训练集的评价指标
Calculate_MAE(train_y_predt_cnn,train_y,'cnn') # 计算cnn模型预测训练集的评价指标
Calculate_MAE(train_y_predt_bp,train_y,'bp') # 计算bp模型预测训练集的评价指标
Calculate_MAE(train_y_predt_lstm,train_y,'lstm') # 计算lstm模型预测训练集的评价指标
Calculate_MAE(train_y_predt_gru,train_y,'gru') # 计算gru模型预测训练集的评价指标

##12、画图,这里只画了第一个特征的测试预测结果
plt.figure(fig_cnt) # 图片序号
xx = [x for x in range(len(test_y))]
plt.plot(xx, test_y[:,0], marker='.', label='test_measure') # x轴为test_y的点数，y轴为测试集量测值，画图采用点标记，标签是'test_measure'
plt.plot(xx, test_y_predt_cnnlstm[:,0], 'r', label='cnnlstm_prediction') # x轴为test_y的点数，y轴为cnnlstm对测试集的预测结果,颜色是红色
plt.plot(xx, test_y_predt_cnn[:,0], 'g', label='cnn_prediction') # x轴为test_y的点数，y轴为cnn对测试集的预测结果,颜色是绿色
plt.plot(xx, test_y_predt_bp[:,0], 'b', label='bp_prediction') # x轴为test_y的点数，y轴为bp对测试集的预测结果,颜色是蓝色
plt.plot(xx, test_y_predt_lstm[:,0], 'c', label='lstm_prediction') # x轴为test_y的点数，y轴为lstm对测试集的预测结果,颜色是青色
plt.plot(xx, test_y_predt_gru[:,0], 'y', label='gru_prediction') # x轴为test_y的点数，y轴为gru对测试集的预测结果,颜色是黄色
plt.ylabel('测试集-特征1', size=15) # y轴的标签，size是字体大小
plt.xlabel('时间步', size=15) # x轴的标签，size是字体大小
plt.legend(fontsize=15) #标题尺寸
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, 'test_feature1_compare.png'), dpi=300)
    # 画图,这里只画了第一个特征的训练预测结果
fig_cnt += 1
plt.figure(fig_cnt) # 图片序号
xx = [x for x in range(len(train_y))] # 取len(train_y)个点数，作为x轴
plt.plot(xx, train_y[:,0], marker='.', label='test_measure') # x轴为train_y的点数，y轴为训练集量测值，画图采用点标记，标签是'test_measure'
plt.plot(xx, train_y_predt_cnnlstm[:,0], 'r', label='cnnlstm_prediction') # x轴为train_y的点数，y轴为cnnlstm对训练集的预测结果,颜色是红色
plt.plot(xx, train_y_predt_cnn[:,0], 'g', label='cnn_prediction') # x轴为train_y的点数，y轴为cnn对训练集的预测结果,颜色是绿色
plt.plot(xx, train_y_predt_bp[:,0], 'b', label='bp_prediction') # x轴为train_y的点数，y轴为bp对训练集的预测结果,颜色是蓝色
plt.plot(xx, train_y_predt_lstm[:,0], 'c', label='lstm_prediction') # x轴为train_y的点数，y轴为lstm对训练集的预测结果,颜色是青色
plt.plot(xx, train_y_predt_gru[:,0], 'y', label='gru_prediction') # x轴为train_y的点数，y轴为gru对训练集的预测结果,颜色是黄色
plt.ylabel('训练集-特征1', size=15) # y轴的标签，size是字体大小
plt.xlabel('时间步', size=15) # x轴的标签，size是字体大小
plt.legend(fontsize=15) #标题尺寸
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, 'train_feature1_compare.png'), dpi=300)
plt.show()



