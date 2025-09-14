import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf

dataset = pd.read_csv("Solar Radiation 2022.csv")

# train & test set
df = pd.read_csv('Solar Radiation 2022.csv')                   # เปลี่ยนพาธ/ชื่อไฟล์ได้ตามจริง
df['Date']  = pd.to_datetime(df['Date'], errors='coerce')      # แปลงเวลาให้เป็น datetime
df['Value'] = pd.to_numeric(df['Value'], errors='coerce')      # ให้ Value เป็นตัวเลข
df = df.dropna(subset=['Date', 'Value']).sort_values('Date').reset_index(drop=True)

df['hour'] = df['Date'].dt.hour
df['doy']  = df['Date'].dt.dayofyear

# รอบวัน
df['sin_hour'] = np.sin(2*np.pi*df['hour']/24.0)
df['cos_hour'] = np.cos(2*np.pi*df['hour']/24.0)
df['sin_doy']  = np.sin(2*np.pi*df['doy']/365.0)
df['cos_doy']  = np.cos(2*np.pi*df['doy']/365.0)

exo_cols = ['sin_hour','cos_hour','sin_doy','cos_doy']
exo = df[exo_cols].to_numpy().astype('float32')

y_all = df['Value'].to_numpy().astype('float32')

# ANN-Function
def make_narx_xy(y, exo_mat, P=24, include_current_x=True, Q=0):
    """
    y        : 1D array ของ target
    exo_mat  : 2D array (N x d) ของ exogenous features ต่อเวลา
    P        : จำนวน lag ของ y (ใช้ y(t-1..t-P))
    include_current_x : ใส่ exogenous ณ เวลา t ด้วยหรือไม่ (ปกติใส่ True)
    Q        : จำนวน lag ของ exogenous (x(t-1..t-Q)), ค่าเริ่มต้น 0 (= ไม่ใส่ lag ของ exo)
    return   : X (N-P-Q x D), y_target (N-P-Q,)
    """
    assert len(y) == len(exo_mat)
    N, d = exo_mat.shape
    start = max(P, Q)
    X_list, y_list = [], []

    for t in range(start, N):
        feats = []
        # y lags: y(t-1..t-P)
        for i in range(1, P+1):
            feats.append(y[t - i])

        # exogenous current: x(t)
        if include_current_x:
            feats.extend(exo_mat[t])      # เพิ่มฟีเจอร์เวลา ณ t

        # exogenous lags: x(t-1..t-Q)
        for j in range(1, Q+1):
            feats.extend(exo_mat[t - j])

        X_list.append(feats)
        y_list.append(y[t])

    X = np.array(X_list, dtype='float32')
    y_target = np.array(y_list, dtype='float32')
    return X, y_target

# 4) กำหนดจำนวน lag และสร้างชุดข้อมูล NARX
P = 24   # ใช้ค่า 24 (เช่น ถ้าข้อมูลเป็นรายชั่วโมง = ใช้ 24 ชั่วโมงล่าสุด)
Q = 0    # ถ้าอยากใช้ exogenous lag ด้วย ให้ตั้ง Q > 0 (เช่น 3)
X, y = make_narx_xy(y_all, exo, P=P, include_current_x=True, Q=Q)

# 5) แบ่ง train/test แบบเรียงตามเวลา (กันข้อมูลรั่ว)
split_idx = int(len(X) * 0.8)          # 80% แรก = train, 20% ท้าย = test
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# 6) สเกลข้อมูล (ช่วยให้ ANN เทรนง่ายขึ้น)
x_scaler = StandardScaler()
y_scaler = MinMaxScaler(feature_range=(0.0, 1.0))

X_train_s = x_scaler.fit_transform(X_train)
X_test_s  = x_scaler.transform(X_test)

y_train_s = y_scaler.fit_transform(y_train.reshape(-1,1)).ravel()
y_test_s  = y_scaler.transform(y_test.reshape(-1,1)).ravel()



# 7) โมเดล ANN (MLP) สำหรับ NARX
tf.random.set_seed(42); np.random.seed(42)  # ให้ผลใกล้เคียงกันทุกครั้ง
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_s.shape[1],)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')  # 0..1
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='mse', metrics=['mae'])

# เทรน (ไม่ shuffle เพื่อคงลำดับเวลา)
history = model.fit(
    X_train_s, y_train_s,
    validation_split=0.1,
    epochs=100,
    batch_size=64,
    shuffle=False,
    verbose=1
)

# 8) ทำนายและแปลงสเกลกลับ
y_pred_s = model.predict(X_test_s).ravel()
y_pred   = y_scaler.inverse_transform(y_pred_s.reshape(-1,1)).ravel()

# 9) ชี้วัดคุณภาพ
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)  # ได้ค่า MSE ตรง ๆ
rmse = np.sqrt(mse)                       # คำนวณ RMSE เอง

print(f"Test MAE:  {mae:.3f}")
print(f"Test RMSE: {rmse:.3f}")

# 10) วาดกราฟเทียบจริง vs พยากรณ์
plt.figure()
plt.plot(y_test, label='Actual')
plt.plot(y_pred, label='Predicted (NARX-ANN)')
plt.title('Solar Radiation: NARX-ANN (Value)')
plt.xlabel('Time index (test)')
plt.ylabel('Value')
plt.legend()
plt.tight_layout()
plt.show()