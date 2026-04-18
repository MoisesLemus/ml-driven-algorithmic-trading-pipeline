import pandas as pd
import time
from datetime import datetime, timedelta
from coinbase.rest import RESTClient

# Configuration
PRODUCT_ID = "SOL-USD"
GRANULARITY = "ONE_MINUTE" 
DAYS_BACK = 30
KEY_FILE_PATH = "/Users/moisesphilo/Documents/Crypto/cdp_api_key.json"

client = RESTClient(key_file=KEY_FILE_PATH)

def get_history_in_batches(days_back):
    all_candles = []
    end_time = datetime.utcnow()
    start_time = end_time - timedelta(days=days_back)
    
    chunk_size = timedelta(minutes=300)
    current_start = start_time

    print(f"Starting batch fetch for {PRODUCT_ID} ({days_back} days)...")

    while current_start < end_time:
        current_end = min(current_start + chunk_size, end_time)
        print(f"Fetching: {current_start.strftime('%Y-%m-%d %H:%M')} to {current_end.strftime('%Y-%m-%d %H:%M')}")
        
        try:
            response = client.get_candles(
                product_id=PRODUCT_ID,
                start=str(int(current_start.timestamp())),
                end=str(int(current_end.timestamp())),
                granularity=GRANULARITY
            )
            
            batch = response.candles 
            if batch:
                all_candles.extend(batch)
            
            current_start = current_end
            time.sleep(0.2) 
            
        except Exception as e:
            # If we hit the "future" error at the very end, we just stop gracefully
            if "future" in str(e).lower():
                break
            print(f"Error fetching batch: {e}")
            break

    if not all_candles:
        return pd.DataFrame()

    # FIX: Convert the objects to a list of dictionaries first
    candle_list = [vars(c) for c in all_candles]
    df = pd.DataFrame(candle_list)

    # FIX: Convert 'start' to numeric first to avoid the FutureWarning
    df["start"] = pd.to_datetime(pd.to_numeric(df["start"]), unit='s')
    
    # Sort and clean
    df = df.sort_values("start").drop_duplicates(subset=['start'])
    return df

try:
    final_df = get_history_in_batches(DAYS_BACK)
    if not final_df.empty:
        # This will create a fresh file with all 30 days
        final_df.to_csv("SOL_USD_1min.csv", index=False)
        print(f"Success! Saved {len(final_df)} rows to SOL_USD_1min.csv")
    else:
        print("No data found. Check your API permissions on [Coinbase Developer Platform](https://portal.cdp.coinbase.com).")
except Exception as e:
    print(f"Critical Error: {e}")
