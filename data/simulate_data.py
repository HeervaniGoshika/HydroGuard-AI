
import numpy as np
import pandas as pd


SECTION_BASELINES = {
    "A": {
        "pressure": 100.0,
        "flow": 50.0,
        "temperature": 30.0
    },
    "B": {
        "pressure": 95.0,
        "flow": 48.0,
        "temperature": 29.0
    },
    "C": {
        "pressure": 90.0,
        "flow": 45.0,
        "temperature": 28.0
    }
}

SECTIONS = ["A", "B", "C"]


def generate_data(
    n=1000,
    episodes=300,
    seed=42,
    pressure_noise=1.0,
    flow_noise=1.0,
    temperature_noise=0.05,
    leak_size_range=(0.1, 1.0),
    leak_start_fraction=(0.4, 0.6)
):

    rng = np.random.default_rng(seed)

    if episodes % 3 != 0:
        raise ValueError(
            "Episodes must be divisible by 3 for balanced sections."
        )

    if n < 10:
        raise ValueError("n must be at least 10.")

    noise_values = [
        pressure_noise,
        flow_noise,
        temperature_noise
    ]

    if any(value < 0 for value in noise_values):
        raise ValueError("Noise values cannot be negative.")

    leak_min, leak_max = leak_size_range
    start_min, start_max = leak_start_fraction

    if not (0 < leak_min <= leak_max <= 1):
        raise ValueError(
            "Leak magnitude must be between 0 and 1."
        )

    if not (0 <= start_min < start_max < 1):
        raise ValueError(
            "Leak start fractions must satisfy 0 <= min < max < 1."
        )

    # Exactly equal representation of A, B and C.
    leak_sections = np.repeat(
        SECTIONS,
        episodes // 3
    )

    rng.shuffle(leak_sections)

    datasets = []

    for episode in range(episodes):

        leak_section = leak_sections[episode]

        leak_start = int(
            rng.integers(
                int(n * start_min),
                int(n * start_max)
            )
        )

        leak_size = float(
            rng.uniform(leak_min, leak_max)
        )

        time_steps = np.arange(n)

        leak_steps = np.maximum(
            time_steps - leak_start + 1,
            0
        )

        for section_name in SECTIONS:

            baseline = SECTION_BASELINES[section_name]

            pressure = (
                baseline["pressure"]
                + rng.normal(0, pressure_noise, n)
            )

            flow = (
                baseline["flow"]
                + rng.normal(0, flow_noise, n)
            )

            temperature = (
                baseline["temperature"]
                + rng.normal(0, temperature_noise, n)
            )

            severity = np.zeros(n)

            if section_name == leak_section:

                active = time_steps >= leak_start

                severity[active] = leak_size

                pressure[active] -= (
                    0.04
                    * leak_size
                    * leak_steps[active]
                )

                flow[active] -= (
                    0.025
                    * leak_size
                    * leak_steps[active]
                )

                temperature[active] += (
                    0.01
                    * leak_size
                    * leak_steps[active]
                )

            pressure = np.maximum(pressure, 0)
            flow = np.maximum(flow, 0)
            temperature = np.maximum(temperature, 0)

            section_df = pd.DataFrame({

                "pressure": pressure,
                "flow": flow,
                "temperature": temperature,

                "severity": severity,

                "section": section_name,
                "leak_section": leak_section,

                "episode_id": episode,
                "time_step": time_steps,

                "leak_start": leak_start,
                "leak_size": leak_size

            })

            datasets.append(section_df)

    return pd.concat(
        datasets,
        ignore_index=True
    )


if __name__ == "__main__":

    dataset = generate_data(
        n=1000,
        episodes=300,
        seed=42
    )

    print("Dataset generated successfully!")

    print("\nDataset shape:")
    print(dataset.shape)

    print("\nSection distribution:")
    print(dataset["section"].value_counts())

    print("\nActual leaking section distribution:")

    print(
        dataset.groupby("episode_id")["leak_section"]
        .first()
        .value_counts()
    )

    print("\nNormal and anomaly distribution:")

    print(
        dataset["severity"]
        .gt(0)
        .value_counts()
        .rename(
            index={
                False: "Normal",
                True: "Anomaly"
            }
        )
    )

    print("\nSample data:")
    print(dataset.head())
