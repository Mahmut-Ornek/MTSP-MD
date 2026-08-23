# Multi-Visit Traveling Salesman Problem with Multi-Drones (MTSP-MD) Optimization

A single-file, high-performance C solver utilizing Adaptive Large Neighborhood Search (ALNS) to optimize collaborative truck-and-multi-drone last-mile delivery routes.

This project solves the Multi-Visit Traveling Salesman Problem with Multi-Drones (MTSP-MD), minimizing total delivery completion time (Makespan) while enforcing payload limits, payload-dependent energy consumption, hovering endurance, and truck-drone synchronization. 

## Features
- **Multi-Visit & Multi-Drone Support:** Allows multiple drones to operate simultaneously from a single truck and enables each drone to serve multiple customer nodes in a single flight.

- **Realistic Energy Model:** Drone energy consumption dynamically accounts for drone self-weight, carried payload (decreasing after each drop-off), travel time, and hovering energy while awaiting truck rendezvous.

- **CPM-like Forward Timing Propagation:** Full solution evaluation via iterative relaxation over the precedence graph formed by truck and drone trajectories.

- **Adaptive Large Neighborhood Search (ALNS):**

    - **5 Destroy Operators:** Random Truck Removal, Worst-Cost Removal, Segment Removal, Drone Trip Removal, Related (Proximity) Removal.

    - **5 Repair Operators:** Truck-Only Insertion, Drone-First Insertion, Greedy Best-Overall Insertion, Regret-2 Insertion, Multi-Customer Drone Greedy Repair.

    - **Simulated Annealing Acceptance:** Escapes local optima using dynamic cooling schedules.

    - **Intensive Local Search:** Embedded 2-opt, customer relocation, drone customer swap, launch/retrieval rendezvous relocation, and trip splitting.

- **Zero External Dependencies:** Pure standard C (C99) implementation with static memory allocation for microsecond-level evaluation speed.

## Problem Definition & Constraints

The solver models a single truck equipped with up to $R$ homogeneous drones starting and ending at depot ``0``:

- **Customer Assignment:** Every customer node is served exactly once, either by truck or by a drone.

- **Launch & Retrieval:** Drones launch and land only at nodes visited by the truck (depot or customer locations).

- **Drone Concurrency ($R$):** Active overlapping drone flights cannot exceed total available drones on board at any point in time.

- **Hovering & Energy:** If a drone reaches a retrieval node before the truck arrives, it hovers and drains battery until retrieval.

## Drone Profiles

The solver includes pre-configured drone profiles derived from the benchmark literature:

| Profile | Payload Capacity ($Q$) | Battery Capacity ($\Theta$) | Drone Speed ($v_U$) | Drone Self-Weight | Consumption Coeff. ($\alpha$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **L** (Low) | 35 | 800 | 2.0 | 5.0 | 1.0 |
| **M** (Medium) | 55 | 1200 | 2.5 | 5.0 | 1.0 |
| **H** (High) | 80 | 1600 | 3.0 | 5.0 | 1.0 |

*(Truck speed is fixed to `1.0`)*

## Compilation

Compile using ``gcc`` with ``-O2`` optimization and the math library flag (``-lm``):

```bash
gcc mtsp_md_final_edited.c -O2 -Wall -Wextra -lm -o mtsp_md_final
```

## Usage

```bash
./mtsp_md_final <dataset.txt> <R> <profile> [seed] [customer_limit]
```

## Parameters

- ``<dataset.txt>``: Path to the Solomon-format benchmark instance (e.g., ``c101.txt``, ``r101.txt``, ``rc101.txt``).

- ``<R>``: Number of drones available on the truck (e.g., ``1``, ``2``, ``3``, ``4``).

- ``<profile>``: Drone specification profile (``L``, ``M``, or ``H``).

- ``[seed]``: *(Optional)* Random seed for reproducibility (Default: ``1``).

- ``[customer_limit]``: *(Optional)* Number of customers to load from the dataset (e.g., ``8``, ``10``, ``25``, ``50``, ``100``).

## Example Commands

```bash
# Run on 8 customers from R101 with 2 Medium-profile drones:
./mtsp_md_final r101.txt 2 M 1 8

# Run on 25 customers from C101 with 2 Low-profile drones:
./mtsp_md_final c101.txt 2 L 1 25

# Run on 100 customers from RC101 with 4 High-profile drones:
./mtsp_md_final rc101.txt 4 H 1 100
```

## Output Format

The solver produces a structured log containing the feasibility status, final makespan, sequential truck route, detailed drone trip metrics (launch/retrieve nodes, flight time, hover time, energy), and dynamic operator weights:

```Plaintext
===============================================================================
FINAL BEST SOLUTION
===============================================================================
Feasible: YES
Reason: Feasible.
Makespan: 177.850000

Truck route:
0 -> 2 -> 3 -> 6 -> 7 -> 0

Drone trips: 3
Trip   1 | launch 0 | customers: 1 -> 5 | retrieve 2 | launch_time 0.000 | drone_arrival 18.230 | retrieve_time 22.400 | hover 4.170 | energy 412.300
Trip   2 | launch 2 | customers: 4 | retrieve 3 | launch_time 22.400 | drone_arrival 31.100 | retrieve_time 31.100 | hover 0.000 | energy 185.200
...
```

## Academic Reference

This implementation benchmarks against and extends the foundational paper:

> **Luo, Z., Liu, Z., & Zhou, M. (2021).** The multi-visit traveling salesman problem with multi-drones. *Transportation Research Part C: Emerging Technologies*, 128, 103172.  
> [https://doi.org/10.1016/j.trc.2021.103172](https://doi.org/10.1016/j.trc.2021.103172)

## Project Information
Developed as part of the multidisciplinary optimization project (ENS001 - Application Development for Optimization) at İstinye University.