import numpy as np
import pandas as pd 
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Flatten, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping


df=pd.read_csv('data/cleaned/processed.csv')
cells = df["battery_id"].unique()

ml_scores=[]
dl_scores=[]
pred_rows=[]


features=['v_mean','v_min','temp_mean','temp_max']

for i in range(0,len(cells)):
    testcell=[cells[i]]
    traincells=[cells[x] for x in range(len(cells)) if x!=i]

    train=df[df['battery_id'].isin(traincells)]
    test=df[df['battery_id'].isin(testcell)]

    X_train=train[features]
    y_train=train['SOH']
    X_test=test[features]
    y_test=test['SOH']
    
    scaler=StandardScaler()
    X_train=scaler.fit_transform(X_train)
    X_test=scaler.transform(X_test)

    mlmodels = {'LinearRegression':LinearRegression(), 'Ridge':Ridge(alpha=1.0),
    'RandomForestRegressor':RandomForestRegressor(n_estimators=100, random_state=42),
    'XGBRegressor':XGBRegressor(n_estimators=100, random_state=42)}

    baseline=mean_absolute_error(y_test, [y_train.mean()]*len(y_test))

    for name, model in mlmodels.items():
        model.fit(X_train, y_train)
        y_pred=model.predict(X_test)
        mae=mean_absolute_error(y_test, y_pred)
        r2=r2_score(y_test, y_pred)
        ml_scores.append({'testcell':testcell[0],'model':name, 'baseline':baseline, 'mae':mae, 'r2':r2,})
        pred_rows.append({'testcell': testcell[0], 'model': name,'cycle': test['cycle'].values, 'actual': y_test.values, 'predicted': y_pred})


ml_scores=pd.DataFrame(ml_scores)

ml_scores.to_csv(r'C:\Users\ASMITA\Desktop\VoltGuard\results\ml_results.csv', index=False)

W=10
def make_windows(data, features, target='SOH', W=10):
    X_list, y_list = [], []
    for cell, g in data.groupby('battery_id'):
        g = g.sort_values('cycle')
        F = g[features].values
        y = g[target].values
        for i in range(W - 1, len(g)):
            X_list.append(F[i - W + 1 : i + 1])
            y_list.append(y[i])
    return np.array(X_list), np.array(y_list)

def build_model(name):

    model=Sequential()
    model.add(Input(shape=(W, len(features))))
    if name=='ANN':
        model.add(Flatten())
        model.add(Dense(32, activation='relu'))
    elif name=='LSTM':
        model.add(LSTM(32))
    model.add(Dropout(0.2))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mae')

    return model

for i in range(0,len(cells)):

    testcell=[cells[i]]
    traincells=[cells[x] for x in range(len(cells)) if x!=i]

    train=df[df['battery_id'].isin(traincells)]
    test=df[df['battery_id'].isin(testcell)]

    scaler=StandardScaler()
    train[features]=scaler.fit_transform(train[features])
    test[features]=scaler.transform(test[features])

    X_train, y_train = make_windows(train, features, W=W)
    X_test,  y_test  = make_windows(test,  features, W=W)
    idx = np.random.RandomState(0).permutation(len(X_train))
    X_train, y_train = X_train[idx], y_train[idx]

    dlmodels=['ANN','LSTM']

    for name in dlmodels:
        tf.keras.utils.set_random_seed(42)
        model=build_model(name)
        earlystopping=EarlyStopping(monitor='val_loss' ,patience=10, restore_best_weights=True)
        model.fit(X_train ,y_train, epochs=100, batch_size=32, validation_split=0.2, callbacks=[earlystopping], verbose=0)
        y_pred=model.predict(X_test, verbose=0).ravel()
        mae=mean_absolute_error(y_test, y_pred)
        r2=r2_score(y_test, y_pred)
        baseline=mean_absolute_error(y_test, [y_train.mean()]*len(y_test))
        dl_scores.append({'testcell':testcell[0], 'model':name, 'baseline':baseline, 'mae':mae, 'r2':r2})
        cyc = test.sort_values('cycle')['cycle'].values[W-1:]
        pred_rows.append({'testcell': testcell[0], 'model':name, 'cycle':cyc, 'actual':y_test, 'predicted': y_pred})


dl_scores=pd.DataFrame(dl_scores)
dl_scores.to_csv(r'C:\Users\ASMITA\Desktop\VoltGuard\results\dl_results.csv', index=False)

pred_rows=pd.DataFrame(pred_rows)
pred_rows.to_csv('results/predictions.csv', index=False)