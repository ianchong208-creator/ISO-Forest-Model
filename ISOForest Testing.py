import time
import joblib
import pandas as pd
import numpy as np

print("Loading model...")
model = joblib.load("iforest_model.joblib")
print("Model loaded.")

def get_new_window():
    """
    Simulated 1-window input.
    MUST match training feature order and count.
    """
    row = {
        "timestamp_ms": int(time.time() * 1000),
        "di_state_bitmap": np.random.randint(0, 256),
        "do_state_bitmap": np.random.randint(0, 256),

        **{f"di_transition_cnt_{i}": np.random.randint(0, 5) for i in range(8)},
        **{f"di_on_time_ms_{i}": np.random.randint(0, 1000) for i in range(8)},
        **{f"do_transition_cnt_{i}": np.random.randint(0, 5) for i in range(8)},

        "wire_break_bitmap": 0,
        "module_fault": 0
    }

    return pd.DataFrame([row])

while True:
    data = get_new_window()

    pred = model.predict(data)[0]
    score = model.decision_function(data)[0]

    if pred == -1:
        print(f"🚨 ANOMALY detected | score={score:.4f}")
    else:
        print(f"OK | score={score:.4f}")

    time.sleep(1)
