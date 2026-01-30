import numpy as np
import pandas as pd

# ======================
# Configuration
# ======================
NUM_SAMPLES = 5000        # increase if training on PC
WINDOW_MS = 1000          # window duration
SEED = 42

np.random.seed(SEED)

rows = []
timestamp = 0

for _ in range(NUM_SAMPLES):
    timestamp += WINDOW_MS

    # Bitmaps
    di_state_bitmap = np.random.randint(0, 256)   # 8 DI
    do_state_bitmap = np.random.randint(0, 256)   # 8 DO

    # Rare events
    wire_break_bitmap = np.random.choice(
        [0, 1, 2, 4, 8, 16, 32, 64, 128],
        p=[0.92, 0.02, 0.015, 0.015, 0.01, 0.01, 0.005, 0.003, 0.002]
    )

    module_fault = np.random.choice([0, 1], p=[0.97, 0.03])

    di_transition = []
    di_on_time = []
    do_transition = []

    for bit in range(8):
        di_on = (di_state_bitmap >> bit) & 1
        do_on = (do_state_bitmap >> bit) & 1

        # DI transitions
        di_t = np.random.poisson(1 if di_on == 0 else 2)
        di_transition.append(np.clip(di_t, 0, 65535))

        # DI ON time (correlated with state)
        if di_on:
            di_on_time.append(np.random.randint(300, WINDOW_MS))
        else:
            di_on_time.append(np.random.randint(0, 200))

        # DO transitions
        do_t = np.random.poisson(1 if do_on == 0 else 2)
        do_transition.append(np.clip(do_t, 0, 65535))

    row = [
        timestamp,
        di_state_bitmap,
        do_state_bitmap,
        *di_transition,
        *di_on_time,
        *do_transition,
        wire_break_bitmap,
        module_fault
    ]

    rows.append(row)

columns = (
    ["timestamp_ms", "di_state_bitmap", "do_state_bitmap"]
    + [f"di_transition_cnt_{i}" for i in range(8)]
    + [f"di_on_time_ms_{i}" for i in range(8)]
    + [f"do_transition_cnt_{i}" for i in range(8)]
    + ["wire_break_bitmap", "module_fault"]
)

df = pd.DataFrame(rows, columns=columns)

df.to_csv("training_data.csv", index=False)
print("Dataset generated:", df.shape)
