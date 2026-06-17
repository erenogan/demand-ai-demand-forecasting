import pandas as pd

print("⏳ Loading historical sales data (train.csv)...")
df = pd.read_csv('train.csv')

df['date'] = pd.to_datetime(df['date'])
print("✅ Data successfully loaded into memory!\n")
print("--- 🧼 STEP 2: Missing Values & Data Integrity Check ---")
#checking total rows,missing cell
print(f"Total Number of Rows: {len(df)}")
print(f"Missing Values Count per Column:\n{df.isnull().sum()}")

print("--- 🏬 STEP 3: Store Performance Analysis (Total Sales) ---")

store_performance = df.groupby('store')['sales'].sum().sort_values(ascending=False)
print(store_performance)
print("\n👉 Engineering Insight: Identify the champion store and the underperforming store.\n")


print("--- 📅 STEP 4: Sales Behavior by Day of the Week ---")
# tarih sütunundan haftanın gününü sayısal olarak çıkarıyoruz
df['day_of_week'] = df['date'].dt.dayofweek
daily_average = df.groupby('day_of_week')['sales'].mean()
day_names = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
daily_average.index = daily_average.index.map(day_names)
print(daily_average)

