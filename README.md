# AI-Assisted Structural Health Monitoring (SHM)

A full-stack engineering project that bridges finite element analysis (FEA) and machine learning to predict mechanical failure in real-time. 

## Overview
Traditional FEA is computationally heavy and cannot be run in real-time on live hardware. This project solves that by modeling an AISI 1020 Steel cantilever beam in **SolidWorks**, extracting the stress-strain linear relationships under varying load cases, and training a **Random Forest Regressor** to predict the maximum von Mises stress instantly using only simulated surface sensor data.

## Tech Stack
* **Mechanical Design & FEA:** SolidWorks Simulation
* **Data Processing & Synthesis:** Python, NumPy, Pandas
* **Machine Learning:** Scikit-Learn (Random Forest)
* **Frontend Dashboard:** Streamlit

## Methodology
1. **CAD Modeling:** Designed a cantilever beam (200x40x20mm) with a central stress-concentration through-hole.
2. **FEA Simulation:** Ran static nodal stress studies from 500 N to 5,000 N to map the stress field and identify the yield failure threshold (351.5 MPa).
3. **Data Generation:** Extracted the physical linear coefficient (1 N = 77,600 Pa) and generated a synthetic dataset of 2,000 loading scenarios, applying 2% Gaussian noise to simulate real-world physical strain gauges.
4. **Model Training:** Trained an ML model to predict the hidden maximum internal stress using only 3 external virtual sensor points.
5. **Deployment:** Built a web interface to allow real-time load testing and failure warning triggering.

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/yourusername/AI-Structural-Health-Monitor.git](https://github.com/yourusername/AI-Structural-Health-Monitor.git)
   cd AI-Structural-Health-Monitor