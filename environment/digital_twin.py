
import numpy as np


class DigitalTwin:

    def __init__(self):

        # ==========================================
        # PIPELINE SECTIONS
        # ==========================================

        self.sections = {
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

        self.section_names = ["A", "B", "C"]

        self.leak_section = None
        self.leak_size = 0.0

        # ==========================================
        # INDIVIDUAL SECTION SENSOR HISTORY
        # ==========================================

        self.section_history = {
            name: {
                "Pressure": [],
                "Flow": [],
                "Temperature": []
            }
            for name in self.section_names
        }

    # ==========================================
    # CREATE SIMULATED LEAK
    # ==========================================

    def create_leak(self):

        self.leak_section = np.random.choice(
            self.section_names
        )

        self.leak_size = np.random.uniform(0.1, 1.0)

    # ==========================================
    # UPDATE DIGITAL TWIN
    # ==========================================

    def update(self):

        # Update actual pipeline condition

        if self.leak_section:

            section = self.sections[self.leak_section]

            section["pressure"] -= 0.04 * self.leak_size

            section["flow"] -= 0.025 * self.leak_size

            section["temperature"] += 0.01 * self.leak_size

            section["pressure"] = max(
                0, section["pressure"]
            )

            section["flow"] = max(
                0, section["flow"]
            )

        # ==========================================
        # GENERATE SENSOR READINGS
        # ==========================================

        sensor_readings = {}

        for name, section in self.sections.items():

            sensor_readings[name] = {

                "pressure": max(
                    0,
                    section["pressure"] + np.random.normal(0, 1)
                ),

                "flow": max(
                    0,
                    section["flow"] + np.random.normal(0, 1)
                ),

                "temperature": max(
                    0,
                    section["temperature"] + np.random.normal(0, 0.05)
                )
            }

        # ==========================================
        # INDIVIDUAL SECTION HISTORY UPDATE
        # ==========================================

        for name in self.section_names:

            sensor = sensor_readings[name]

            history = self.section_history[name]

            history["Pressure"].append(
                sensor["pressure"]
            )

            history["Flow"].append(
                sensor["flow"]
            )

            history["Temperature"].append(
                sensor["temperature"]
            )

            # Keep latest 50 readings

            for key in history:

                history[key] = history[key][-50:]

        return sensor_readings

    # ==========================================
    # GET SECTION HISTORY
    # ==========================================

    def get_section_history(self, section_name):

        if section_name not in self.section_names:
            raise ValueError("Invalid pipeline section")

        return self.section_history[section_name]

    # ==========================================
    # GET ACTIVE LEAK SECTION
    # ==========================================

    def get_leak_section(self):

        return self.leak_section
