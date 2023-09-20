import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix

data = pd.read_csv("ah_kalbim.csv")
print("data shape:",data.shape)
print("ilk beş veri:",data.head())
print("data analizi:",data.describe())
print("null değer kontrolü:",data.isnull().sum())
correlation_matrix = data.corr()

data.hist(figsize=(12,12))
plt.show()

plt.figure(figsize=(10, 6))
sns.countplot(x='gogus_agrı_tipi', data=data, palette='Set2')
plt.xlabel('Göğüs Ağrı Tipi')
plt.ylabel('Sayı')
plt.title('Miktar')
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.1)
plt.title('Korelasyon Matrisi', fontsize=22)
plt.show()

plt.figure(figsize=(20,20))
sns.lineplot(x="gogus_agrı_tipi",y="amac",color="blue",data=data)
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x="gogus_agrı_tipi", y="amac", data=data, ci=None)
plt.xlabel("Göğüs Ağrı Tipi")
plt.ylabel("Amaç")
plt.title("Göğüs Ağrı Tipi ve Amaç İlişkisi")
plt.show()

plt.figure(figsize=(10, 6))
sns.boxplot(x='gogus_agrı_tipi', y='Kolesterol', data=data)
plt.title('Kolestrol Seviyeleri ve Göğüs Ağrı Tipi İlişkisi')
plt.xlabel('Göğüs Ağrı Tipi')
plt.ylabel('Kolestrol Seviyeleri')
plt.show()

plt.figure(figsize=(10, 6))
sns.lineplot(x='gogus_agrı_tipi', y='depresyon_ST', data=data)
plt.title('Depresyon Seviyeleri ve Göğüs Ağrı Tipi İlişkisi')
plt.xlabel('Göğüs Ağrı Tipi')
plt.ylabel('Depresyon Seviyeleri')
plt.show()

pd.crosstab(data.yas,data.gogus_agrı_tipi).plot(kind="bar",figsize=(20,6))
plt.title('Yaşa Göre Göğüs Ağrı Tipi Grafiği')
plt.xlabel('Yaş')
plt.ylabel('Sayı')
plt.show()

pd.crosstab(data.cinsiyet,data.gogus_agrı_tipi).plot(kind="bar",figsize=(15,6),color=['purple','#AA1111',"black","blue" ])
plt.title('Cinsiyete Göre Göğüs Ağrı Tipi Grafiği')
plt.xlabel('Cinsiyet (0 = Kadın, 1 = Erkek)')
plt.legend(["Göğüs Ağrı Tipi 0", "Göğüs Ağrı Tipi 1","Göğüs Ağrı Tipi 2","Göğüs Ağrı Tipi 3"])
plt.ylabel('Sayı')
plt.show()

x = data.drop(["gogus_agrı_tipi"], axis=1).values
y = data["gogus_agrı_tipi"].values

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=40)

from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

from keras.models import Sequential
from keras.layers import Dense,Dropout
from keras.callbacks import EarlyStopping
#####################################################

model=Sequential()
model=Sequential()
model.add(Dense(units=128, activation="relu"))
model.add(Dropout(0.5))
model.add(Dense(units=64, activation="relu"))
model.add(Dropout(0.5))
model.add(Dense(units=32, activation="relu"))
model.add(Dropout(0.5))
model.add(Dense(units=4, activation="softmax"))
model.compile(loss="sparse_categorical_crossentropy",optimizer="RMSprop", metrics=["accuracy"]) #verileri 0 1 arasına dönüştürdük
earlystopping = EarlyStopping(monitor="val_loss",mode="min",verbose=1,patience=30)
model.fit(x_train,y_train,epochs=300,validation_data=(x_test,y_test),verbose=1,callbacks=[earlystopping])

y_train = pd.get_dummies(y_train)
y_test = pd.get_dummies(y_test)

loss_values = model.history.history['loss']
val_loss_values = model.history.history['val_loss']


y_predict=model.predict(x_test)

y_pred = np.zeros_like(y_predict)
y_pred[np.arange(len(y_predict)), y_predict.argmax(1)] = 1

plt.figure(figsize=(10, 6))
plt.plot(loss_values, label='Training Loss')
plt.plot(val_loss_values, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.show()


from sklearn.metrics import mean_squared_error, mean_absolute_error

mae = mean_absolute_error(y_test,y_pred)
print("Ortalama Mutlak Hata: ", mae)

mse = mean_squared_error(y_test,y_pred)
print("Ortalama Kare Hatası:", mse)