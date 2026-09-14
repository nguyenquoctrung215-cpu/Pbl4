import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
# ============================================================
# 1. CONFIG
# ============================================================

SEED = 20
N_SAMPLES = 1000
POINTS = 40

T = 50

EPOCHS = 1500
BATCH_SIZE = 64
LEARNING_RATE = 1e-3

MODEL_FILE = "diffusion_route_weights.pth"
DATA_FILE = "trajectory_dataset.npz"

DEVICE = torch.device("cpu")

# ============================================================
# 2. FIX RANDOM SEED
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Giúp kết quả dễ tái lập hơn
    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
# ============================================================
# 3. CREATE DATASET
# ============================================================

def create_dataset():
    set_seed(SEED)
    x = np.linspace(
        -1,
        1,
        POINTS
    ).astype(np.float32)
    curves = []
    rng = np.random.RandomState(SEED)
    for i in range(N_SAMPLES):
        amplitude = (
            1.0 +
            rng.normal(0, 0.05)
        )
        frequency = (
            2.0 +
            rng.normal(0, 0.05)
        )
        phase = rng.normal(
            0,
            0.03
        )
        y = amplitude * np.sin(
            frequency * x + phase
        )
        curves.append(
            y.astype(np.float32)
        )
    y = np.stack(curves)
    np.savez(
        DATA_FILE,
        x=x,
        y=y
    )
    return x, y
# ============================================================
# 4. LOAD DATASET
# ============================================================

def load_dataset():
    if os.path.exists(DATA_FILE):
        data = np.load(DATA_FILE)
        x = data["x"]
        y = data["y"]
        print("Loaded existing dataset.")
    else:
        print("Creating dataset...")
        x, y = create_dataset()
    print()
    print("========== DATASET ==========")
    print("Number of trajectories:", len(y))
    print("Points per trajectory :", y.shape[1])
    print("Dataset file          :", DATA_FILE)
    return x, y
# ============================================================
# 5. DIFFUSION SCHEDULE
# ============================================================
beta = torch.linspace(
    1e-4,
    0.02,
    T
)
alpha = 1.0 - beta
alpha_bar = torch.cumprod(
    alpha,
    dim=0
)
# ============================================================
# 6. DENOISING NETWORK
# ============================================================
class DenoiseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            # 40 trajectory values
            # + 1 timestep
            nn.Linear(
                POINTS + 1,
                256
            ),
            nn.ReLU(),
            nn.Linear(
                256,
                256
            ),
            nn.ReLU(),
            # Predict 40 noise values
            nn.Linear(
                256,
                POINTS
            )
        )
    def forward(self, y, t):
        # Normalize timestep
        t = (
            t.float()
            .unsqueeze(1)
            / T
        )
        # Combine trajectory and timestep
        input_data = torch.cat(
            [y, t],
            dim=1
        )
        return self.network(
            input_data
        )
# ============================================================
# 7. ADD NOISE
# ============================================================
def add_noise(y0, t):
    noise = torch.randn_like(y0)
    ab = alpha_bar[
        t
    ].unsqueeze(1)
    yt = (
        torch.sqrt(ab) * y0
        +
        torch.sqrt(1.0 - ab) * noise
    )
    return yt, noise
# ============================================================
# 8. TRAIN MODEL
# ============================================================
def train_model(dataset_y):
    print()
    print("========== TRAINING ==========")
    set_seed(SEED)
    model = DenoiseNet().to(
        DEVICE
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )
    y_all = torch.tensor(
        dataset_y,
        dtype=torch.float32
    )
    for epoch in range(
        1,
        EPOCHS + 1
    ):
        permutation = torch.randperm(
            N_SAMPLES
        )
        total_loss = 0.0
        batch_count = 0
        for start in range(
            0,
            N_SAMPLES,
            BATCH_SIZE
        ):
            indices = permutation[
                start:start + BATCH_SIZE
            ]
            y0 = y_all[
                indices
            ].to(DEVICE)
            # Random timestep
            t = torch.randint(
                0,
                T,
                (len(indices),),
                dtype=torch.long
            )
            # Forward Diffusion
            yt, real_noise = add_noise(
                y0,
                t
            )
            # Predict noise
            predicted_noise = model(
                yt,
                t
            )
            # MSE Loss
            loss = nn.functional.mse_loss(
                predicted_noise,
                real_noise
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batch_count += 1
        average_loss = (
            total_loss /
            batch_count
        )
        if (
            epoch == 1
            or epoch % 100 == 0
            or epoch == EPOCHS
        ):
            print(
                f"Epoch {epoch:4d}/{EPOCHS}"
                f" | Loss = "
                f"{average_loss:.6f}"
            )
    torch.save(
        model.state_dict(),
        MODEL_FILE
    )
    print()
    print(
        "Model saved:",
        MODEL_FILE
    )
    return model
# ============================================================
# 9. LOAD TRAINED MODEL
# ============================================================
def load_model():
    if not os.path.exists(
        MODEL_FILE
    ):
        print()
        print(
            "ERROR: Chưa có model."
        )
        print(
            "Hãy chạy:"
        )
        print(
            "python diffusion_trajectory.py train"
        )
        return None
    model = DenoiseNet().to(
        DEVICE
    )
    model.load_state_dict(
        torch.load(
            MODEL_FILE,
            map_location=DEVICE
        )
    )
    model.eval()
    print()
    print(
        "Loaded model:",
        MODEL_FILE
    )
    return model
# ============================================================
# 10. REVERSE DIFFUSION
# ============================================================
@torch.no_grad()
def generate_trajectory(
    model,
    seed
):
    set_seed(seed)
    # Start from random noise
    y = torch.randn(
        1,
        POINTS
    )
    # Reverse:
    # T-1 -> 0
    for t_value in reversed(
        range(T)
    ):
        t = torch.tensor(
            [t_value],
            dtype=torch.long
        )
        # Predict noise
        predicted_noise = model(
            y,
            t
        )
        a = alpha[
            t_value
        ]

        ab = alpha_bar[
            t_value
        ]

        b = beta[
            t_value
        ]
        # Calculate mean
        mean = (
            1.0 /
            torch.sqrt(a)
        ) * (
            y
            -
            (
                b /
                torch.sqrt(
                    1.0 - ab
                )
            )
            * predicted_noise
        )
        if t_value > 0:

            noise = torch.randn_like(
                y
            )

            y = (
                mean
                +
                torch.sqrt(b)
                * noise
            )
        else:
            y = mean
    return y.squeeze(0).numpy()

# ============================================================
# 11. PATH LENGTH
# ============================================================
def calculate_path_length(
    x,
    y
):
    dx = np.diff(x)
    dy = np.diff(y)
    distances = np.sqrt(
        dx ** 2 +
        dy ** 2
    )
    return float(
        np.sum(distances)
    )
# ============================================================
# 12. SMOOTHNESS
# ============================================================
def calculate_smoothness(y):
    second_difference = np.diff(
        y,
        n=2
    )
    return float(
        np.mean(
            np.abs(
                second_difference
            )
        )
    )
# ============================================================
# 13. EVALUATION
# ============================================================
def evaluate_trajectory(
    x,
    y
):
    length = calculate_path_length(
        x,
        y
    )
    smooth = calculate_smoothness(
        y
    )
    return length, smooth
# ============================================================
# 14. PLOT MULTIPLE TRAJECTORIES
# ============================================================
def plot_multiple_trajectories(x, results):
    plt.figure(figsize=(9, 5))
    for seed, y, length, smooth in results:
        plt.plot(
            x,
            y,
            linewidth=2,
            label=f"Seed {seed}"
        )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(
        "Diffusion Model - Generated 2D Trajectories"
    )
    plt.grid(
        True,
        alpha=0.3
    )
    plt.legend()
    plt.tight_layout()
    filename = "trajectory_all_seeds.png"
    plt.savefig(
        filename,
        dpi=150
    )
    plt.show()
    print(
        "Saved:",
        filename
    )
# ============================================================
# 15. GENERATE MULTIPLE TRAJECTORIES
# ============================================================
def generate_multiple(
    model,
    x
):
    seeds = [
        20,
        50,
        100,
        200,
        500
    ]
    results = []
    print()
    print(
        "========== EVALUATION =========="
    )
    print(
        f"{'Seed':<10}"
        f"{'Path Length':<20}"
        f"{'Smoothness':<20}"
    )
    print("-" * 50)
    for seed in seeds:

        y = generate_trajectory(
            model,
            seed
        )
        length, smooth = (
            evaluate_trajectory(
                x,
                y
            )
        )
        results.append(
            (
                seed,
                y,
                length,
                smooth
            )
        )

        print(
            f"{seed:<10}"
            f"{length:<20.6f}"
            f"{smooth:<20.6f}"
        )

    return results

# ============================================================
# 16. MAIN
# ============================================================
if __name__ == "__main__":
    print()
    print(
        "=============================================="
    )
    print(
        " DIFFUSION MODEL FOR 2D TRAJECTORY GENERATION"
    )
    print(
        "=============================================="
    )
    # Load dataset
    x, dataset_y = load_dataset()
    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    if len(sys.argv) >= 2:
        command = sys.argv[1].lower()
    else:
        command = "sample"
    if command == "train":
        train_model(
            dataset_y
        )
        print()
        print(
            "Training hoàn tất."
        )
        print(
            "Bây giờ chạy:"
        )
        print(
            "python diffusion_trajectory.py sample"
        )
    # --------------------------------------------------------
    # SAMPLE
    # --------------------------------------------------------
    elif command == "sample":
        model = load_model()
        if model is not None:
            results = generate_multiple(
                model,
                x
            )
            # Vẽ tất cả trajectory với các seed khác nhau
        plot_multiple_trajectories(
            x,
            results
        )
            
    else:
        print()
        print(
            "Lệnh không hợp lệ."
        )

        print()
        print(
            "Training:"
        )

        print(
            "python diffusion_trajectory.py train"
        )

        print()
        print(
            "Generate:"
        )

        print(
            "python diffusion_trajectory.py sample"
        )