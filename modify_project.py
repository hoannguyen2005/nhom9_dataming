import os
import glob
import yaml

def replace_in_files():
    # 1. Update params.yaml
    with open("configs/params.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    config['paths']['raw_data'] = "data/raw/weatherHistory.csv"
    
    config['preprocessing']['numeric_columns'] = [
        "Temperature (C)",
        "Apparent Temperature (C)",
        "Humidity",
        "Wind Speed (km/h)",
        "Wind Bearing (degrees)",
        "Visibility (km)",
        "Pressure (millibars)"
    ]
    config['preprocessing']['categorical_columns'] = [
        "Precip Type",
        "Season"
    ]
    config['preprocessing']['target_column'] = "Summary"
    
    config['discretization'] = {
        "Temperature (C)": {
            "bins": [-50.0, 0.0, 15.0, 30.0, 60.0],
            "labels": ["Very_Cold", "Cold", "Mild", "Hot"]
        },
        "Humidity": {
            "bins": [0.0, 0.4, 0.7, 0.9, 1.2],
            "labels": ["Low", "Medium", "High", "Very_High"]
        },
        "Wind Speed (km/h)": {
            "bins": [0.0, 10.0, 25.0, 50.0, 200.0],
            "labels": ["Calm", "Light", "Moderate", "Strong"]
        },
        "Visibility (km)": {
            "bins": [0.0, 2.0, 5.0, 10.0, 30.0],
            "labels": ["Very_Low", "Low", "Medium", "High"]
        }
    }
    
    config['time_series']['target_columns'] = ["Temperature (C)", "Humidity"]
    
    with open("configs/params.yaml", "w", encoding="utf-8") as f:
        yaml.dump(config, f, sort_keys=False)
        
    print("Updated configs/params.yaml")

    # 2. Update loader.py
    with open("src/data/loader.py", "r", encoding="utf-8") as f:
        content = f.read()
    
    content = content.replace(
        "EXPECTED_COLUMNS = [\n    \"Temperature\",\n    \"Humidity\",\n    \"Wind Speed\",\n    \"Precipitation (%)\",\n    \"Cloud Cover\",\n    \"Atmospheric Pressure\",\n    \"UV Index\",\n    \"Season\",\n    \"Visibility (km)\",\n    \"Location\",\n    \"Weather Type\",\n]",
        "EXPECTED_COLUMNS = [\n    \"Formatted Date\",\n    \"Summary\",\n    \"Precip Type\",\n    \"Temperature (C)\",\n    \"Apparent Temperature (C)\",\n    \"Humidity\",\n    \"Wind Speed (km/h)\",\n    \"Wind Bearing (degrees)\",\n    \"Visibility (km)\",\n    \"Loud Cover\",\n    \"Pressure (millibars)\",\n    \"Daily Summary\"\n]"
    )
    with open("src/data/loader.py", "w", encoding="utf-8") as f:
        f.write(content)
    print("Updated loader.py")
    
    # 3. Update cleaner.py (add season extraction)
    with open("src/data/cleaner.py", "r", encoding="utf-8") as f:
        content = f.read()
    
    missing_func = """    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        \"\"\"Fill or drop missing values.\"\"\"
        df = df.copy()
        n_before = df.isnull().sum().sum()

        if "Loud Cover" in df.columns:
            df.drop(columns=["Loud Cover"], inplace=True)
        if "Daily Summary" in df.columns:
            df.drop(columns=["Daily Summary"], inplace=True)
            
        if "Formatted Date" in df.columns:
            dates = pd.to_datetime(df["Formatted Date"], utc=True)
            months = dates.dt.month
            conditions = [
                months.isin([12, 1, 2]),
                months.isin([3, 4, 5]),
                months.isin([6, 7, 8]),
                months.isin([9, 10, 11])
            ]
            choices = ["Winter", "Spring", "Summer", "Autumn"]
            df["Season"] = np.select(conditions, choices, default="Unknown")"""
    
    # replace the handle_missing function
    import re
    content = re.sub(
        r'    def handle_missing.*?n_before = df\.isnull\(\)\.sum\(\)\.sum\(\)', 
        missing_func, 
        content, 
        flags=re.DOTALL
    )
    with open("src/data/cleaner.py", "w", encoding="utf-8") as f:
        f.write(content)
    print("Updated cleaner.py")
    
    # 4. Update builder.py (time index and interactions)
    with open("src/features/builder.py", "r", encoding="utf-8") as f:
        content = f.read()
        
    time_idx_func = """    @staticmethod
    def add_time_index(df: pd.DataFrame, start_date: str = "2020-01-01") -> pd.DataFrame:
        df = df.copy()
        if "Formatted Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Formatted Date"], utc=True)
            df.set_index("Date", inplace=True)
            df.sort_index(inplace=True)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df = df[numeric_cols].resample("D").mean().dropna()
            print(f"[features] Resampled into daily time series: {len(df)} rows")
            return df
        
        dates = pd.date_range(start=start_date, periods=len(df), freq="D")
        df.index = dates
        df.index.name = "Date"
        print(f"[features] Added time index: {dates[0].date()} -> {dates[-1].date()}")
        return df"""
        
    content = re.sub(
        r'    @staticmethod\n    def add_time_index.*?return df', 
        time_idx_func, 
        content, 
        flags=re.DOTALL
    )
    
    interaction_func = """    @staticmethod
    def build_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
        \"\"\"Add domain-informed interaction columns.\"\"\"
        df = df.copy()

        if "Temperature (C)" in df.columns and "Humidity" in df.columns:
            df["Temp_x_Humidity"] = df["Temperature (C)"] * df["Humidity"]
        if "Wind Speed (km/h)" in df.columns and "Pressure (millibars)" in df.columns:
            df["Wind_x_Pressure"] = df["Wind Speed (km/h)"] * df["Pressure (millibars)"]

        print("[features] Added interaction features")
        return df"""
        
    content = re.sub(
        r'    @staticmethod\n    def build_interaction_features.*?return df', 
        interaction_func, 
        content, 
        flags=re.DOTALL
    )
    with open("src/features/builder.py", "w", encoding="utf-8") as f:
        f.write(content)
    print("Updated builder.py")
    
    # 5. Global text replacements in notebooks and app
    replacements = {
        "'Weather Type'": "'Summary'",
        '"Weather Type"': '"Summary"',
        "'Temperature'": "'Temperature (C)'",
        '"Temperature"': '"Temperature (C)"',
        "'Wind Speed'": "'Wind Speed (km/h)'",
        '"Wind Speed"': '"Wind Speed (km/h)"',
        "Cloud Cover": "Precip Type",
        "Precipitation (%)": "Pressure (millibars)",
        "weather_classification_data.csv": "weatherHistory.csv"
    }
    
    files_to_update = glob.glob("notebooks/*.ipynb") + ["app.py", "scripts/run_pipeline.py"]
    for path in files_to_update:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        for old, new in replacements.items():
            text = text.replace(old, new)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
            
    print("Global replacements completed.")

if __name__ == "__main__":
    replace_in_files()
