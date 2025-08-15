import pandas as pd, joblib, json
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

def train_and_save():
    df = pd.read_csv('sao-paulo-properties-april-2019.csv')
    df = df[df['Negotiation Type'].str.lower() == 'rent']
    features = ['Condo','Size','Rooms','Toilets','Suites','Parking','Elevator','Furnished','Swimming Pool','New']
    X = df[features]
    y = df['Price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    joblib.dump(model, 'model.pkl')
    with open('model_meta.json', 'w') as f:
        json.dump({'mae': mae, 'r2': r2, 'features': features}, f, indent=2)
    print(f"Treinado: MAE={mae}, R2={r2}")

if __name__ == '__main__':
    train_and_save()