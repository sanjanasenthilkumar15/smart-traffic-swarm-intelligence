# Swarm Intelligence-Based Smart Traffic Management for Non-Lane-Based Indian Roads

Decentralised traffic signal control in which every junction runs its own neural controller and coordinates with its neighbours over MQTT, with no central controller. Developed in SUMO and designed for edge inference.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue) ![SUMO](https://img.shields.io/badge/SUMO-simulation-green) ![ONNX](https://img.shields.io/badge/ONNX-edge%20inference-lightgrey) ![MQTT](https://img.shields.io/badge/MQTT-coordination-orange)

**KPIT Sparkle Techathon 2026: National Finalist (Top 16 of 2,400+ teams)** · Team InnovateX, RMK Engineering College · Category: Virtual Engineering and Simulation Driven Systems for Intelligent Vehicle Engineering

> **Scope.** All results below come from simulation in SUMO. This is not a field deployment.

---

## Why this problem

Signals in Chennai run on fixed timers: the same green time whether 50 vehicles are waiting or none, and no response to an ambulance in the queue. As we understand it, adaptive systems in other Indian cities such as Bengaluru rely on centralised controllers, and decentralised approaches developed abroad generally assume lane-based traffic, which does not match mixed, non-lane-disciplined Indian roads. This project explores a decentralised controller built for those conditions.

## Approach

- Each junction is an independent agent running its own ONNX model. There is no central controller.
- Neighbouring junctions exchange state over MQTT publish/subscribe and coordinate signal timing.
- Emergency vehicles get priority through cryptographically signed messages (HMAC-SHA256), so a spoofed request cannot trigger a green corridor.
- Inference is designed for edge hardware (Raspberry Pi 5 class).

### Controller (V2)

| Item | Detail |
| --- | --- |
| Model | Feed-forward neural network exported to ONNX |
| Inputs (9) | 4 queue lengths, 4 approach speeds, 1 emergency flag |
| Architecture | 2 hidden layers, 3-phase decision output |
| Training | Supervised, on data logged from fixed-signal baseline runs in SUMO (this is **not** reinforcement learning) |
| Forecaster | GRU, 30-step rolling window, predicts queue about 30 s ahead; forecast is fed into the controller input. Converged to MSE 0.2038 after 60 epochs |
| Inference | ONNX under 20 ms, GRU under 5 ms; designed to a total budget under 25 ms per decision on Raspberry Pi 5 |
| Coordination | MQTT multi-junction messaging with signed emergency topics; about 3.2 s swarm consensus |
| Emergency security | `emergency_auth.py`: vehicle-type whitelist, timestamp expiry and HMAC-SHA256 signature check; all three checks tested |
| Onboarding | Per-junction JSON configuration |

---

## Results

### V2: real road network (MG Road, Bengaluru)

Network built from OpenStreetMap using the SUMO OSM Web Wizard, a heterogeneous Indian junction layout. Swarm controller compared with a fixed-timer baseline in SUMO.

| Metric | Fixed timer | Swarm controller | Change |
| --- | --- | --- | --- |
| Average waiting time | 26.96 s | 10.16 s | −62.3% |
| Average time loss | 42.27 s | 24.98 s | −40.9% |
| Average trip duration | 124.58 s | 108.20 s | −13.2% |
| Total wait time | 10,164 s | 3,717 s | −63.4% |

Emergency handling: 6 emergency events were handled and cleared, with an average clearing time of 55.5 s.

### Evaluation protocol

- Baseline: fixed-time controller (cycle length: *to be stated*).
- Simulator: SUMO (version: *to be stated*), same demand file for both controllers.
- Repeated runs and random seeds: *to be filled after repeated trials*. The figures above come from a single configuration until then and should be read as such.

### V1 prototype (2 to 4 intersections)

Earlier prototype, kept for history. Swarm vs fixed timer:

| Metric | Fixed baseline | Swarm | Improvement |
| --- | --- | --- | --- |
| Average delay | 98.7 s | 87.6 s | 11% lower |
| Max queue | 124 vehicles | 116 vehicles | 6% shorter |
| Throughput | 118 veh/hr | 200 veh/hr | 69% higher |
| Stalled vehicles | 10 | 0 | 10 → 0 |
| Edge inference | n/a | under 20 ms | |

Data: `comparison_results.csv`, `traffic_training_data.csv`.

---

## Development journey

1. **Rule-based baseline** (`baseline_system.py`): fixed thresholds, no learning. This is the system we compare against.
2. **Neural controller** (`train_model.py` → `traffic_model.onnx`): trained on queue and density data from baseline runs; exported with `export_to_onnx.py`; scaler saved as `traffic_scaler.pkl`.
3. **MQTT multi-agent coordination** (`adaptive_signal_mqtt.py`, `mqtt_dashboard.py`): junctions publish and subscribe to each other's states.
4. **V2**: real OSM road network, GRU queue forecaster, authenticated emergency pre-emption, per-junction configuration and an analytics dashboard (Streamlit + Plotly).

## Project structure

```
├── baseline_system.py        # Fixed-timer controller (baseline)
├── adaptive_signal.py        # Core adaptive signal controller
├── adaptive_signal_mqtt.py   # MQTT-enabled multi-junction controller
├── adaptive_system.py        # Full system: ML + MQTT
├── emergency_auth.py         # HMAC-SHA256 emergency authentication
├── mqtt_dashboard.py         # Real-time MQTT dashboard
├── train_model.py            # Neural network training
├── export_to_onnx.py         # Export to ONNX
├── data_logger.py            # Simulation data logging
├── launch_junction.py        # Junction launcher
├── comparison.py             # Baseline vs swarm comparison
├── app.py                    # Main entry point
├── traffic_model.onnx / traffic_model.pth / traffic_scaler.pkl / model_config.pkl
├── kpit.sumocfg, kpit.net.xml, road.net.net.xml   # SUMO config and networks
├── baseline_tripinfo.xml, adaptive_tripinfo.xml, tripinfos.xml
├── traffic_training_data.csv, comparison_results.csv, training_history.png
├── run_junction_J1.bat, run_junction_J2.bat, run_junction_J3.bat
└── requirements.txt
```

## How to run

**Prerequisites:** Python 3.8+, [SUMO](https://eclipse.dev/sumo/) (with `sumo-gui`) and an MQTT broker (for example Mosquitto).

```bash
pip install -r requirements.txt
```

```bash
# 1. Baseline (fixed timer)
python baseline_system.py

# 2. Train and export the neural controller
python train_model.py
python export_to_onnx.py

# 3. Single junction
python adaptive_signal.py

# 4. Multi-junction with MQTT coordination
python adaptive_signal_mqtt.py

# 5. Full system
python app.py

# 6. Compare baseline vs swarm
python comparison.py

# 7. Dashboard
python mqtt_dashboard.py
```

On Windows, start each junction with `run_junction_J1.bat`, `run_junction_J2.bat` and `run_junction_J3.bat`.

---

## System architecture

Parts marked **implemented**, **emulated** or **planned** so the scope is clear.

```
Edge gateway (per junction)   [<20 ms inference · ~3.2 s swarm consensus]
├── ONNX Runtime: neural controller inference        implemented
├── MQTT broker: inter-junction coordination         implemented
├── Signed emergency messages (HMAC-SHA256)          implemented
└── Local config → signal actuation                  implemented (in SUMO)

Field sensing
├── Camera detection                                 emulated
├── Radar speed sensing                              emulated
├── Loop detector                                    emulated in SUMO
└── V2X OBU/RSU                                      planned

Cloud back end (optional, not built)
├── Model training and repository                    planned
├── TimescaleDB metrics storage                      planned
└── Analytics dashboard                              planned
```

## Deployment cost estimate (design target, not measured)

| Tier | Estimated cost per junction | Assumptions |
| --- | --- | --- |
| Retrofit | about ₹15,000–20,000 | Raspberry Pi 5 (₹8,000–12,000), installation (about ₹5,000), enclosure and networking (about ₹3,000); reuses existing CCTV |
| Greenfield | about ₹35,000–40,000 | As above plus a new camera |

## Limitations

- Simulation only, on a small number of networks. No field pilot yet.
- The controller is trained on data from fixed-signal baseline runs. Generalisation to unseen demand and to other cities has not been tested.
- Results are not yet averaged over repeated runs with different random seeds (see Evaluation protocol).
- Sensing is emulated, not measured from real cameras or radar.
- Judges' feedback on real-world fit, per-junction cost and security of MQTT/V2X communication is being addressed in V2 (signed emergency messages, retrofit cost tier). Further security hardening and real-world validation remain open.

## Future work

- Train the controller with reinforcement learning in a SUMO environment and compare it with the supervised controller.
- Ablation: the same controller with and without neighbour communication, to isolate the effect of coordination.
- Validation on real Chennai traffic footage and a small field pilot at one or two junctions.
- Congestion forecasting over a longer horizon; transit and pedestrian integration.

## Related work

Our first-author IEEE paper on trusted and explainable federated reinforcement learning for privacy-preserving edge cyber-physical systems (ICSFT 2026) studies the learning and trust side of this setting. DOI: [10.1109/ICSFT67370.2026.11566201](https://doi.org/10.1109/ICSFT67370.2026.11566201).

A manuscript on this project is in preparation.

## Team

| Name | Role |
| --- | --- |
| Sanjana M S | Team Lead |
| Akshaya Swati R | Team Member |
| Yuvashree M | Team Member |
| Mabel Dannee S | Team Member |
| Varun CM | Mentor, Associate Professor, RMK Engineering College |

## Demo

Watch the live simulation demo  https://drive.google.com/file/d/1gKGzVckTvcz8XcxWt2YfLAiNDfdXXrcP/view?usp=sharing . It shows fixed timer and swarm control side by side, real-time queue, throughput and delay metrics, emergency vehicle priority, and the MQTT dashboard.
